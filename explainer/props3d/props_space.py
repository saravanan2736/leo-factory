"""Objects: space, sky and landscape (earth, moon, sun, ringed planet, star, clouds, rain, snow, wind, tree, plant, mountain, volcano, sea)."""
import math
import os
import random

import bpy
import numpy as np
from mathutils import Matrix, Vector, noise as mnoise

import kit as K
from kit import TAU
from props_registry import prop

D = bpy.data
PI = math.pi
TEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex", "space_")


# ================================================================== helpers: shader nodes
class Net:
    """Short way to write shader nodes: n.math("ADD", a, b), n.noise(vec, scale=3), ... values or sockets both work."""

    def __init__(self, name, clear=True):
        self.m = D.materials.new(name); self.m.use_nodes = True
        self.nt = self.m.node_tree
        if clear:
            self.nt.nodes.clear()
            self.out = self.nt.nodes.new("ShaderNodeOutputMaterial")

    def node(self, kind, **props):
        n = self.nt.nodes.new("ShaderNode" + kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def set(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.nt.links.new(v, sock)
        elif v is not None:
            if sock.type == "RGBA" and not isinstance(v, (int, float)) and len(v) == 3:
                v = (*v, 1)
            elif sock.type in ("VECTOR", "RGBA") and isinstance(v, (int, float)):
                v = (v,) * (3 if sock.type == "VECTOR" else 4)
            sock.default_value = v

    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.node("Math", operation=op, use_clamp=clamp)
        for s, v in zip(n.inputs, (a, b, c)):
            self.set(s, v)
        return n.outputs[0]

    def vmath(self, op, a, b=None, scale=None):
        n = self.node("VectorMath", operation=op); self.set(n.inputs[0], a); self.set(n.inputs[1], b)
        if scale is not None:
            self.set(n.inputs["Scale"], scale)
        return n.outputs["Value"] if op in ("LENGTH", "DOT_PRODUCT", "DISTANCE") else n.outputs[0]

    def coord(self, kind="Object"):
        return self.node("TexCoord").outputs[kind]

    def map(self, v, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)):
        n = self.node("Mapping"); self.set(n.inputs[0], v); self.set(n.inputs[1], loc); self.set(n.inputs[2], rot); self.set(n.inputs[3], scale)
        return n.outputs[0]

    def noise(self, v, scale=1.0, detail=5, rough=0.55, w=None, dist=0.0, lac=2.0):
        n = self.node("TexNoise", noise_dimensions="4D" if w is not None else "3D")
        self.set(n.inputs["Vector"], v); self.set(n.inputs["Scale"], scale); self.set(n.inputs["Detail"], detail); self.set(n.inputs["Roughness"], rough)
        self.set(n.inputs["Distortion"], dist); self.set(n.inputs["Lacunarity"], lac)
        if w is not None:
            self.set(n.inputs["W"], w)
        return n.outputs[0]

    def voronoi(self, v, scale=1.0, feature="F1", w=None, out="Distance", rand=1.0):
        n = self.node("TexVoronoi", feature=feature, voronoi_dimensions="4D" if w is not None else "3D")
        self.set(n.inputs["Vector"], v); self.set(n.inputs["Scale"], scale); self.set(n.inputs["Randomness"], rand)
        if w is not None:
            self.set(n.inputs["W"], w)
        return n.outputs[out]

    def remap(self, v, a, b, c=0.0, d=1.0, smooth=False):
        n = self.node("MapRange"); n.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
        for s, q in zip(n.inputs, (v, a, b, c, d)):
            self.set(s, q)
        return n.outputs[0]

    def ramp(self, v, stops, ease=False):
        n = self.node("ValToRGB"); e = n.color_ramp.elements
        if ease:
            n.color_ramp.interpolation = "EASE"
        while len(e) < len(stops):
            e.new(0.5)
        for q, (p, c) in zip(e, stops):
            c = (c, c, c) if isinstance(c, (int, float)) else c
            q.position = p; q.color = (*c, 1) if len(c) == 3 else c
        self.set(n.inputs[0], v)
        return n.outputs[0]

    def mix(self, f, a, b, blend="MIX"):
        n = self.node("MixRGB", blend_type=blend); self.set(n.inputs[0], f); self.set(n.inputs[1], a); self.set(n.inputs[2], b)
        return n.outputs[0]

    def sep(self, v):
        n = self.node("SeparateXYZ"); self.set(n.inputs[0], v); return n.outputs

    def comb(self, x=0.0, y=0.0, z=0.0):
        n = self.node("CombineXYZ")
        for s, v in zip(n.inputs, (x, y, z)):
            self.set(s, v)
        return n.outputs[0]

    def image(self, file, v=None, colour=True, sphere=False):
        n = self.node("TexEnvironment" if sphere else "TexImage"); n.interpolation = "Cubic"
        n.image = D.images.load(TEX + file, check_existing=True)
        n.image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        if not sphere:
            n.extension = "EXTEND"
        self.set(n.inputs[0], v)
        return n

    def bump(self, h, strength=1.0, dist=0.02, normal=None):
        n = self.node("Bump"); self.set(n.inputs["Strength"], strength); self.set(n.inputs["Distance"], dist); self.set(n.inputs["Height"], h)
        self.set(n.inputs["Normal"], normal)
        return n.outputs[0]

    def shader(self, **inputs):
        """Principled surface; Base_Color=..., Roughness=..."""
        n = self.node("BsdfPrincipled")
        for k, v in inputs.items():
            self.set(n.inputs[k.replace("_", " ")], v)
        return n.outputs[0]

    def emit(self, rgb, power=1.0):
        n = self.node("Emission"); self.set(n.inputs[0], rgb); self.set(n.inputs[1], power); return n.outputs[0]

    def clear(self):
        return self.node("BsdfTransparent").outputs[0]

    def blend(self, f, a, b):
        n = self.node("MixShader"); self.set(n.inputs[0], f); self.set(n.inputs[1], a); self.set(n.inputs[2], b); return n.outputs[0]

    def surface(self, s):
        self.nt.links.new(s, self.out.inputs["Surface"]); return self.m

    def volume(self, s):
        self.nt.links.new(s, self.out.inputs["Volume"]); return self.m

    def value(self, v=0.0):
        """A number that anim() can change: keep the node and set .outputs[0].default_value."""
        n = self.node("Value"); n.outputs[0].default_value = v; return n


# ================================================================== helpers: light, shapes
def relight(key=1.0, fill=1.0, rim=1.0, top=1.0, world=None):
    """Turn the studio lamps up or down."""
    for n, k in (("key", key), ("fill", fill), ("rimL", rim), ("rimR", rim), ("top", top)):
        D.objects[n].data.energy *= k
    if world is not None:
        next(n for n in bpy.context.scene.world.node_tree.nodes if n.type == "BACKGROUND").inputs[1].default_value = world


def sun_lamp(direction, power, soft=0.6, rgb=(1.0, 0.96, 0.90)):
    """Sunlight coming from a direction; it stays still while the object turns."""
    l_ = D.lights.new("sun", "SUN"); l_.energy = power; l_.angle = math.radians(soft); l_.color = rgb
    o = D.objects.new("sun", l_); bpy.context.collection.objects.link(o)
    o.rotation_euler = (-Vector(direction)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    k = D.objects["key"]; o.parent = k; o.matrix_parent_inverse = k.matrix_world.inverted()
    return o


def ball(r, m=None, parent=None, loc=(0, 0, 0), seg=192, shadow=True):
    o = K.sphere(r, loc, m, parent=parent, seg=seg); o.visible_shadow = shadow
    return o


def fast(verts, faces, m=None, smooth=True, parent=None, name="fast", uv=None, attr=None, loc=(0, 0, 0)):
    """Big mesh from numpy arrays: verts (n, 3), faces (k, 3 or 4). uv per vertex; attr = {name: value per vertex}."""
    verts = np.asarray(verts, np.float32); faces = np.asarray(faces, np.int32); k, w = faces.shape
    me = D.meshes.new(name); me.vertices.add(len(verts)); me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(k * w); me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(k); me.polygons.foreach_set("loop_start", np.arange(0, k * w, w, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.full(k, bool(smooth)))
    if uv is not None:
        me.uv_layers.new(name="uv").data.foreach_set("uv", np.asarray(uv, np.float32)[faces.ravel()].ravel())
    for n, v in (attr or {}).items():
        me.attributes.new(n, "FLOAT", "POINT").data.foreach_set("value", np.asarray(v, np.float32).ravel())
    me.update(calc_edges=True)
    o = D.objects.new(name, me); K.link(o, parent); o.location = loc
    if m:
        me.materials.append(m)
    return o


def grid_faces(ny, nx, wrap=False):
    a = np.arange(ny * nx).reshape(ny, nx)
    if wrap:
        a = np.concatenate([a, a[:, :1]], 1)
    return np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]], -1).reshape(-1, 4)


def frame(w, h=None, loc=(0, 0, 1), keep=()):
    """Fit the picture to this invisible window (half width, half height) instead of the boxes around round things."""
    h = h or w
    for o in bpy.context.scene.objects:
        o["nofit"] = 0 if o.name.split(".")[0] in keep else 1
    o = K.mesh_obj("frame", [(-w, 0, -h), (w, 0, -h), (w, 0, h), (-w, 0, h)], [(0, 1, 2, 3)], None, 0, loc=loc)
    o.visible_camera = o.visible_diffuse = o.visible_glossy = o.visible_shadow = o.visible_transmission = o.visible_volume_scatter = False
    return o


def plain_colours():
    """For things that shine by themselves: no film curve, so orange stays orange."""
    v = bpy.context.scene.view_settings; v.view_transform = "Standard"; v.look = "None"


def ease(u, a=0.0, b=1.0):
    u = min(1.0, max(0.0, (u - a) / (b - a)))
    return u * u * (3 - 2 * u)


# ================================================================== the earth
SUN = Vector((-0.62, -1.0, 0.62)).normalized()


def lonlat(n):
    """Direction for the equirectangular pictures (longitude 0 = +x, 90 E = +y)."""
    return n.vmath("MULTIPLY", n.coord("Object"), (1, -1, 1))


def earth_mat(cut=False):
    n = Net("earth"); v = lonlat(n)
    col = n.image("earth.jpg", v, sphere=True).outputs[0]
    d = n.sep(n.image("earth_d.jpg", v, False, True).outputs[0])
    c = n.node("HueSaturation"); c.inputs["Saturation"].default_value = 1.22; c.inputs["Value"].default_value = 1.0; n.set(c.inputs["Color"], col)
    waves = n.noise(n.coord("Object"), 60, 4, .6)
    nrm = n.bump(d[0], 1.0, 0.030)
    return n.surface(n.shader(Base_Color=c.outputs[0], Roughness=n.math("ADD", n.remap(d[1], 0, 1, .92, .30), n.math("MULTIPLY", waves, .12)),
                              Specular_IOR_Level=n.remap(d[1], 0, 1, .08, .55), Normal=nrm))


def cloud_mat():
    n = Net("clouds"); v = lonlat(n)
    d = n.sep(n.image("earth_d.jpg", v, False, True).outputs[0])
    s = n.shader(Base_Color=(.93, .94, .96), Roughness=1.0, Specular_IOR_Level=0.0, Normal=n.bump(d[2], 1.0, .016))
    return n.surface(n.blend(n.math("POWER", d[2], .85), n.clear(), s))


def air_mat(R, r, rgb=(.16, .42, 1.0), power=2.1, inner=1.0):
    """Thin air around a ball of radius r, on a shell of radius R: brightest at the edge, only on the day side."""
    n = Net("air"); g = n.node("NewGeometry")
    c = n.math("ABSOLUTE", n.vmath("DOT_PRODUCT", g.outputs["Normal"], g.outputs["Incoming"]))
    e = math.sqrt(1 - (r / R) ** 2)
    a = n.ramp(c, [(0, 0), (e * .45, .16), (e, .62), (e * 1.5, .40 * inner), (min(.9, e * 3), .13 * inner), (1, .02)])
    day = n.remap(n.vmath("DOT_PRODUCT", g.outputs["Position"] if False else g.outputs["Normal"], tuple(SUN)), -.25, .55, .02, 1, True)
    tint = n.ramp(c, [(0, rgb), (e, tuple(q * .55 + .45 * w for q, w in zip(rgb, (.45, .75, 1)))), (1, rgb)])
    return n.surface(n.blend(n.math("MULTIPLY", a, day), n.clear(), n.emit(tint, power)))


def globe(parent, clouds=True):
    """Earth with moving weather and air; returns (ball, clouds). Longitude 79 E faces the camera at rotation 0."""
    e = ball(1.0, earth_mat(), parent)
    c = ball(1.0065, cloud_mat(), parent) if clouds else None
    a = ball(1.028, air_mat(1.028, 1.0, inner=.40), parent, shadow=False)
    a.visible_glossy = a.visible_diffuse = False
    return e, c


HOME = math.radians(-90 - 79)            # India in front


@prop("earth", loop=True, frames=120, ground=False, tags="photo-real earth from space turning, India in front at the start", cam=dict(height=3.0, look=(0, 0, 1)), fit=0.95, samples=40)
def earth():
    relight(0, 0, .10, 0, .035); sun_lamp(SUN, 3.7)
    g = K.empty((0, 0, 1)); g.rotation_euler = (0, math.radians(12), 0)
    e, c = globe(g); frame(1.03)

    def anim(u):
        a = TAU * u - 0.30 * math.sin(TAU * u)            # lingers a little on India
        e.rotation_euler = (0, 0, HOME + a); c.rotation_euler = (0, 0, HOME + a)
    return anim


# ================================================================== the moon
@prop("moon", swing=16, ground=False, tags="full moon, near side with dark seas, craters and rays", cam=dict(height=1.0, look=(0, 0, 1)), fit=0.95, samples=40)
def moon():
    relight(0, 0, 0, 0, .10); sun_lamp((-.62, -1.35, .34), 7.6, .5, (1, .98, .95))
    n = Net("moon"); v = lonlat(n)
    col = n.image("moon.jpg", v, sphere=True).outputs[0]; h = n.image("moon_h.jpg", v, False, True).outputs[0]
    fine = n.noise(n.coord("Object"), 55, 8, .68)
    b = n.bump(fine, .35, .004, n.bump(h, 1.0, .055))
    n.surface(n.shader(Base_Color=n.mix(1, col, n.remap(fine, .3, .7, .92, 1.06), "MULTIPLY"), Roughness=1.0, Specular_IOR_Level=0.0, Diffuse_Roughness=1.0, Normal=b))
    o = ball(1.0, n.m, loc=(0, 0, 1)); o.rotation_euler = (0, 0, -PI / 2); frame(1.0)


# ================================================================== the ringed planet
@prop("planet", loop=True, frames=120, ground=False, tags="gas giant with rings like Saturn", cam=dict(height=3.6, look=(0, 0, 1)), fit=1.17, samples=48)
def planet():
    relight(0, 0, .05, 0, .03); s = sun_lamp((-.80, -1.0, .62), 4.4, .25)
    g = K.empty((0, 0, 1)); g.rotation_euler = (math.radians(4), math.radians(-20), 0)
    n = Net("planet"); v = lonlat(n)
    col = n.image("planet.jpg", v, sphere=True).outputs[0]
    n.surface(n.shader(Base_Color=col, Roughness=.9, Specular_IOR_Level=.05))
    b = ball(1.0, n.m, g); b.scale = (1, 1, .915)
    r = Net("rings"); q = r.vmath("LENGTH", r.coord("Object"))
    im = r.image("ring.png", r.comb(r.remap(q, 1.10, 2.30), .5)); im.interpolation = "Linear"
    grain = r.noise(r.comb(q, 0, 0), 420, 3, .6)
    lit = r.mix(1, im.outputs[0], r.remap(grain, .3, .7, .86, 1.08), "MULTIPLY")
    df = r.node("BsdfDiffuse"); r.set(df.inputs[0], lit)
    tl = r.node("BsdfTranslucent"); r.set(tl.inputs[0], lit)
    r.surface(r.blend(im.outputs[1], r.clear(), r.blend(.25, r.blend(.25, df.outputs[0], tl.outputs[0]), r.emit(lit, .55))))
    rr = np.linspace(1.10, 2.30, 5); th = np.linspace(0, TAU, 257)[:-1]
    V = np.stack([np.outer(rr, np.cos(th)), np.outer(rr, np.sin(th)), np.zeros((5, 256))], -1).reshape(-1, 3)
    fast(V, grid_faces(5, 256, True), r.m, True, g, "ring")

    def anim(u):
        b.rotation_euler = (0, 0, TAU * u)
    return anim


# ================================================================== the earth cut open
def shell(r, m, parent, lon0, lon1, step=0.75, shadow=True):
    """Ball without the northern wedge between two angles (degrees); all pieces share the same smooth normals."""
    nx, ny = int(360 / step), int(180 / step)
    lo = np.radians(lon0 + np.arange(nx + 1) * step); la = np.radians(-90 + np.arange(ny + 1) * step)
    LO, LA = np.meshgrid(lo, la)
    V = np.stack([np.cos(LA) * np.cos(LO), np.cos(LA) * np.sin(LO), np.sin(LA)], -1) * r
    F = grid_faces(ny + 1, nx + 1); i, j = np.meshgrid(np.arange(nx), np.arange(ny)); i, j = i.ravel(), j.ravel()
    keep = ~((j >= ny // 2) & (i * step < lon1 - lon0 - 1e-6))
    o = fast(V.reshape(-1, 3), F[keep], m, True, parent, "shell"); o.visible_shadow = shadow
    me = o.data; no = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", no)
    me.normals_split_custom_set_from_vertices((V.reshape(-1, 3) / r).tolist())
    return o


def inside_mat():
    """Rock and molten metal by distance from the middle: crust, upper mantle, lower mantle, liquid outer core."""
    n = Net("inside"); p = n.coord("Object"); r0 = n.vmath("LENGTH", p)
    wob = n.noise(p, 5, 5, .6); r = n.math("ADD", r0, n.math("MULTIPLY", n.math("SUBTRACT", wob, .5), .020))
    dirn = n.vmath("NORMALIZE", p)
    # slow currents: streaks that run outwards and curl
    cur = n.noise(n.vmath("ADD", n.vmath("SCALE", dirn, scale=5.0), n.vmath("SCALE", p, scale=2.2)), 1.7, 7, .62, dist=1.1)
    fine = n.noise(p, 26, 7, .68)
    base = n.ramp(r, [(.19, (.62, .30, .06)), (.50, (.50, .15, .02)), (.545, (.42, .09, .012)), (.552, (.20, .020, .006)), (.60, (.42, .050, .012)), (.80, (.40, .075, .020)), (.888, (.36, .095, .034)),
                      (.896, (.20, .070, .034)), (.955, (.16, .072, .042)), (.964, (.075, .050, .038)), (1.0, (.13, .095, .070))])
    col = n.mix(1, base, n.remap(cur, .30, .72, .45, 1.45), "MULTIPLY"); col = n.mix(1, col, n.remap(fine, .3, .7, .70, 1.25), "MULTIPLY")
    glow = n.ramp(r, [(.19, .36), (.30, .20), (.50, .13), (.546, .11), (.552, .050), (.62, .034), (.80, .010), (.90, .0), (1, 0)])
    hot = n.ramp(r, [(.19, (1, .50, .10)), (.40, (1, .30, .03)), (.546, (1, .17, .010)), (.56, (1, .10, .012)), (1, (1, .08, .01))])
    hot = n.mix(1, hot, n.remap(cur, .32, .68, .25, 1.9), "MULTIPLY"); hot = n.mix(1, hot, n.remap(fine, .3, .7, .75, 1.25), "MULTIPLY")
    h = n.math("ADD", n.math("MULTIPLY", cur, .7), n.math("MULTIPLY", fine, .5))
    return n.surface(n.shader(Base_Color=col, Roughness=.62, Specular_IOR_Level=.35, Emission_Color=hot, Emission_Strength=n.math("MULTIPLY", glow, 2.4), Normal=n.bump(h, .8, .035)))


@prop("earth_cut", swing=9, ground=False, tags="earth cut open: thin crust, mantle, liquid outer core, glowing inner core", cam=dict(height=4.4, look=(0, 0, 1)), fit=0.95, samples=48)
def earth_cut():
    relight(.07, .3, .10, .10, .05); sun_lamp((-.45, -1.0, .55), 3.6, 1.0)
    g = K.empty((0, 0, 1)); w = K.empty(parent=g); a0, a1 = 92, 182                     # the wedge lies east of India
    w.rotation_euler = (0, 0, math.radians(-90 - 118))                                 # India on the left, both cut faces open to the camera
    shell(1.0, earth_mat(), w, a0, a1); shell(1.0065, cloud_mat(), w, a0, a1)
    air = shell(1.028, air_mat(1.028, 1.0, inner=.40), w, a0, a1, shadow=False); air.visible_glossy = air.visible_diffuse = False
    m = inside_mat(); nr, na = 60, 60
    rr = np.linspace(.12, 1.0005, nr); t = np.linspace(0, PI / 2, na)
    R, T = np.meshgrid(rr, t, indexing="ij"); C, S = R * np.cos(T), R * np.sin(T); Z = np.zeros_like(R)
    for a in (a0, a1):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        fast(np.stack([C * c, C * s, S], -1).reshape(-1, 3), grid_faces(nr, na), m, True, w, "face")
    T2 = np.radians(a0) + T
    fast(np.stack([R * np.cos(T2), R * np.sin(T2), Z], -1).reshape(-1, 3), grid_faces(nr, na), m, True, w, "face")
    n = Net("innercore"); p = n.coord("Object"); g_ = n.node("NewGeometry")
    cr = n.noise(p, 9, 7, .62, dist=.6); fc = n.vmath("DOT_PRODUCT", g_.outputs["Normal"], g_.outputs["Incoming"])
    c = n.ramp(cr, [(.30, (1, .52, .13)), (.50, (1, .74, .34)), (.66, (1, .90, .62))])
    n.surface(n.shader(Base_Color=(.9, .6, .3), Roughness=.5, Emission_Color=c, Emission_Strength=n.math("MULTIPLY", n.remap(fc, 0, 1, .8, 2.6), 1.0), Normal=n.bump(cr, .5, .02)))
    ball(.192, n.m, w, seg=96); frame(1.03)


# ================================================================== sun and star
def boil(n, vec, clock, scale, detail=6, rough=.6, speed=1.0, dist=0.0):
    """Noise that keeps changing and is the same again after one turn of the clock (0..1)."""
    a = n.noise(vec, scale, detail, rough, n.math("MULTIPLY", clock, speed), dist)
    b = n.noise(vec, scale, detail, rough, n.math("MULTIPLY", n.math("SUBTRACT", clock, 1.0), speed), dist)
    f = clock                                                    # equal contrast all the way through the change
    wa, wb = n.math("SQRT", n.math("SUBTRACT", 1.0, f, clamp=True)), n.math("SQRT", f)
    return n.math("ADD", .5, n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", a, .5), wa), n.math("MULTIPLY", n.math("SUBTRACT", b, .5), wb)))


def camera_plane(size, m, loc=(0, 0, 1), back=0.0, height=1.0, dist=8.0):
    """Square that faces the camera, for light around a ball. Does not count for the framing."""
    d = Vector((0, -dist, height)) - Vector(loc); d.normalize()
    o = K.mesh_obj("glow", [(-size, -size, 0), (size, -size, 0), (size, size, 0), (-size, size, 0)], [(0, 1, 2, 3)], m, 0)
    o.location = Vector(loc) - d * back; o.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); o["nofit"] = 1
    o.visible_shadow = o.visible_diffuse = o.visible_glossy = False
    return o


@prop("sun", loop=True, frames=120, ground=False, tags="the sun, boiling plasma ball with corona and flares", cam=dict(height=1.0, look=(0, 0, 1)), fit=0.97, samples=40)
def sun():
    relight(0, 0, 0, 0, 0); plain_colours()
    n = Net("sun"); p = n.coord("Object"); ck = n.value(); u = ck.outputs[0]
    g = n.node("NewGeometry"); mu = n.vmath("DOT_PRODUCT", g.outputs["Normal"], g.outputs["Incoming"])
    big = boil(n, p, u, 2.3, 5, .6, .35, .5)
    w = n.vmath("ADD", p, n.vmath("SCALE", n.comb(big, n.math("SUBTRACT", 1, big), big), scale=.10))
    gran = boil(n, w, u, 21, 4, .62, 1.5, .8)                     # grains
    fil = boil(n, w, u, 6.5, 7, .66, .8, 1.6)                     # threads and brighter network
    spots = n.remap(boil(n, p, u, 2.9, 3, .5, .12), .70, .76, 0, 1, True)
    v = n.math("ADD", n.math("MULTIPLY", gran, .62), n.math("ADD", n.math("MULTIPLY", fil, .78), n.math("MULTIPLY", big, .42)))
    v = n.remap(v, .66, 1.18, 0, 1); v = n.math("SUBTRACT", v, n.math("MULTIPLY", spots, .5))
    v = n.math("ADD", v, n.math("MULTIPLY", n.math("SUBTRACT", n.math("POWER", n.math("MAXIMUM", mu, .001), .55), .78), .55))
    c = n.ramp(v, [(0, (.16, .010, .001)), (.22, (.55, .055, .003)), (.42, (.95, .19, .012)), (.62, (1, .40, .035)), (.80, (1, .66, .14)), (1, (1, .90, .48))])
    n.surface(n.emit(c, n.remap(v, 0, 1, .85, 1.25)))
    o = ball(1.0, n.m, loc=(0, 0, 1), seg=256)
    # corona: long rays and a soft inner glow
    k = Net("corona"); q = k.coord("Object"); r = k.vmath("LENGTH", q); d = k.vmath("NORMALIZE", q); ck2 = k.value(); u2 = ck2.outputs[0]
    ray = boil(k, k.vmath("ADD", d, k.vmath("SCALE", q, scale=.08)), u2, 5.5, 6, .62, .45, .3)
    ray2 = boil(k, k.vmath("ADD", d, k.vmath("SCALE", q, scale=.35)), u2, 2.0, 3, .5, .25)
    h = k.math("SUBTRACT", r, 1.0)
    fall = k.math("EXPONENT", k.math("MULTIPLY", h, -7.5)); far = k.math("EXPONENT", k.math("MULTIPLY", h, -3.4))
    a = k.math("ADD", k.math("MULTIPLY", fall, .80), k.math("MULTIPLY", far, k.math("MULTIPLY", k.remap(ray, .38, .72, 0, 1), k.remap(ray2, .35, .65, .25, 1.0))))
    a = k.math("MULTIPLY", a, k.remap(r, 1.12, 1.385, 1, 0, True), clamp=True)
    col = k.ramp(h, [(0, (1, .50, .08)), (.12, (1, .26, .025)), (.6, (.9, .11, .010))])
    k.surface(k.blend(a, k.clear(), k.emit(col, 1.15)))
    camera_plane(1.7, k.m, back=.05)
    # prominences: arched curtains of glowing gas that rise from the surface and come down to it again
    f = Net("flare"); uv = f.sep(f.coord("UV")); at = f.node("Attribute"); at.attribute_name = "glow"; sd = f.node("ObjectInfo"); ck3 = f.value()
    lng, crs = uv[0], uv[1]; away = f.math("ABSOLUTE", f.math("SUBTRACT", f.math("MULTIPLY", crs, 2), 1))
    wob = f.math("MULTIPLY", f.math("SUBTRACT", f.noise(f.comb(f.math("MULTIPLY", lng, 5), sd.outputs["Random"], 0), 1, 3), .5), 1.3)
    st = boil(f, f.comb(f.math("MULTIPLY", lng, 2.6), f.math("ADD", f.math("MULTIPLY", crs, 5.5), wob), f.math("MULTIPLY", sd.outputs["Random"], 40)), ck3.outputs[0], 1.6, 7, .66, .9, .5)      # long strands
    lump = boil(f, f.comb(f.math("MULTIPLY", lng, 5), f.math("MULTIPLY", crs, 1.2), f.math("MULTIPLY", sd.outputs["Random"], 90)), ck3.outputs[0], 1.0, 4, .6, .7)                        # knots of gas
    gauss = f.math("EXPONENT", f.math("MULTIPLY", f.math("POWER", f.math("ADD", away, f.math("MULTIPLY", f.math("SUBTRACT", lump, .5), .9)), 2), -5.5)); edge = f.remap(away, .70, 1, 1, 0, True)
    ho = f.remap(f.math("ABSOLUTE", f.math("SUBTRACT", f.math("MULTIPLY", lng, 2), 1)), .0, .85, .62, 1.0, True)                      # thinner at the top
    core = f.math("MULTIPLY", f.math("MULTIPLY", f.remap(st, .36, .70, .05, 1.15, True), f.remap(lump, .30, .60, .30, 1.0, True)), f.math("MULTIPLY", gauss, ho))
    halo = f.math("MULTIPLY", f.math("EXPONENT", f.math("MULTIPLY", f.math("POWER", away, 2), -3.2)), .30)
    fa = f.math("MULTIPLY", f.mix(at.outputs["Fac"], core, halo), edge, clamp=True)
    f.surface(f.blend(fa, f.clear(), f.emit(f.ramp(fa, [(0, (.90, .10, .008)), (.35, (1, .24, .022)), (.75, (1, .42, .075)), (1, (1, .66, .22))]), 1.15)))
    ps = K.empty((0, 0, 1))
    for ang, half, hh, lean, wd, dep in ((57, .235, .300, .05, .105, .00), (52, .130, .150, -.03, .060, .02), (151, .165, .185, -.06, .085, .00), (-33, .120, .125, .03, .060, .00), (236, .085, .075, .0, .045, .00)):
        nu = 72; t = np.linspace(0, 1, nu); an = np.radians(ang) - half * np.cos(PI * t) + lean * np.sin(PI * t) + .012 * np.sin(9 * t + ang); rd = .955 + (hh + .045) * np.sin(PI * t) ** .72 + .010 * np.sin(13 * t + ang) * np.sin(PI * t)
        cx, cz = rd * np.cos(an), rd * np.sin(an); tx, tz = np.gradient(cx), np.gradient(cz); L = np.hypot(tx, tz); nx_, nz_ = -tz / L, tx / L
        for g_, k_, y_ in ((1.0, 2.3, .012), (0.0, 1.0, 0.0)):
            w_ = wd * k_ * (.62 + .50 * np.sin(PI * t)); v = np.linspace(-1, 1, 9)[:, None]
            P_ = np.stack([cx + nx_ * w_ * v, np.full((9, nu), y_ - dep), cz + nz_ * w_ * v], -1).reshape(-1, 3); uv_ = np.stack([np.tile(t, (9, 1)), np.repeat((v + 1) / 2, nu, 1)], -1).reshape(-1, 2)
            q_ = fast(P_, grid_faces(9, nu), f.m, True, ps, "flare", uv_, {"glow": np.full(9 * nu, g_)}); q_.visible_shadow = q_.visible_diffuse = q_.visible_glossy = False
    frame(1.36)

    def anim(t):
        t = t % 1.0
        for q_ in (ck, ck2, ck3):
            q_.outputs[0].default_value = t
        o.rotation_euler = (0, 0, .10 * math.sin(TAU * t))
    return anim


@prop("star", loop=True, frames=96, ground=False, tags="bright blue-white star with light rays", cam=dict(height=1.0, look=(0, 0, 1)), fit=0.97, samples=40)
def star():
    relight(0, 0, 0, 0, 0); plain_colours()
    n = Net("star"); p = n.coord("Object"); ck = n.value(); u = ck.outputs[0]
    g = n.node("NewGeometry"); mu = n.vmath("DOT_PRODUCT", g.outputs["Normal"], g.outputs["Incoming"])
    v = n.math("ADD", n.math("MULTIPLY", boil(n, p, u, 7, 7, .66, .8, 1.2), .8), n.math("MULTIPLY", boil(n, p, u, 2.2, 4, .6, .35), .5))
    v = n.math("ADD", n.remap(v, .45, .85, .10, .85), n.math("MULTIPLY", n.math("POWER", n.math("MAXIMUM", mu, .001), .6), .30))
    c = n.ramp(v, [(0, (.03, .13, .85)), (.35, (.12, .36, 1)), (.65, (.42, .70, 1)), (1, (.92, .97, 1))])
    n.surface(n.emit(c, n.remap(v, 0, 1, .9, 1.5)))
    o = ball(1.0, n.m, loc=(0, 0, 1))
    k = Net("starglow"); q = k.coord("Object"); r = k.vmath("LENGTH", q); d = k.vmath("NORMALIZE", q); ck2 = k.value(); x, y, _ = k.sep(q)
    ray = boil(k, d, ck2.outputs[0], 7, 5, .6, .4); pul = k.value(1.0)
    h = k.math("MAXIMUM", k.math("SUBTRACT", r, .86), 0)
    glow = k.math("ADD", k.math("MULTIPLY", k.math("EXPONENT", k.math("MULTIPLY", h, -5.0)), .62), k.math("MULTIPLY", k.math("EXPONENT", k.math("MULTIPLY", h, -1.9)), k.remap(ray, .3, .7, .10, .46)))

    def spike(a, b, wid, ln, amp):                                # thin cross of light, as seen through a telescope
        a, b = k.math("ABSOLUTE", a), k.math("ABSOLUTE", b)
        thin = k.math("EXPONENT", k.math("MULTIPLY", k.math("DIVIDE", b, wid), -1.0))
        return k.math("MULTIPLY", k.math("MULTIPLY", thin, k.math("EXPONENT", k.math("DIVIDE", a, -ln))), k.math("MULTIPLY", amp, pul.outputs[0]))
    off = k.remap(r, .62, .865, .05, 1, True)                     # the light in front of the ball itself stays weak
    s1, s2 = k.math("MULTIPLY", k.math("ADD", x, y), .7071), k.math("MULTIPLY", k.math("SUBTRACT", x, y), .7071)
    sp = k.math("ADD", k.math("ADD", spike(x, y, .035, .85, 2.6), spike(y, x, .035, .85, 2.6)), k.math("ADD", spike(s1, s2, .022, .45, 1.4), spike(s2, s1, .022, .45, 1.4)))
    a = k.math("MULTIPLY", k.math("MULTIPLY", k.math("ADD", glow, sp), off), k.remap(r, 1.4, 2.24, 1, 0, True), clamp=True)
    col = k.ramp(a, [(0, (.05, .20, 1)), (.45, (.16, .42, 1)), (1, (.72, .87, 1))])
    k.surface(k.blend(a, k.clear(), k.emit(col, k.remap(a, 0, 1, 1.0, 1.3))))
    camera_plane(2.4, k.m, back=-1.02); frame(2.2)

    def anim(t):
        t = t % 1.0
        ck.outputs[0].default_value = ck2.outputs[0].default_value = t
        pul.outputs[0].default_value = 1 + .22 * math.sin(TAU * t) + .10 * math.sin(3 * TAU * t)
    return anim


# ================================================================== clouds
def cauliflower(seed, w=1.0, d=.62, h=.72, towers=9, levels=(12, 8), flat=0.0):
    """Balls piled up like a cumulus: a few big heaps, smaller heaps on them, small ones on those; flat underneath. (x, y, z, r) rows."""
    rnd = np.random.default_rng(seed); out = []
    for k in range(towers):
        t = (k + .5) / towers * 2 - 1 + rnd.uniform(-.08, .08)
        top = h * max(.20, (1 - abs(t + .10) ** 1.5)) * rnd.uniform(.66, 1.10); r = .30 * (1 - .40 * abs(t)) * rnd.uniform(.9, 1.15)
        y = rnd.uniform(-.5, .5) * d; z = r * .55
        while z < top:
            out.append((t * w + rnd.uniform(-.06, .06), y + rnd.uniform(-.08, .08), z, r)); z += r * .85; r *= rnd.uniform(.78, .97)
    for x in np.linspace(-.92, .92, 9):                          # the common flat base
        out.append((x * w, rnd.uniform(-.35, .35) * d, .13, .19))
    cur = np.array(out); allb = [cur]
    for lv, n in enumerate(levels):
        new = []
        for x, y, z, r in cur:
            v = rnd.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1)[:, None]; v[:, 2] = np.where(v[:, 2] < -.25, -v[:, 2], v[:, 2])
            q = r * rnd.uniform(.32, .56, n)
            new.append(np.concatenate([np.array([x, y, z]) + v * (r * rnd.uniform(.78, .98, n))[:, None], q[:, None]], 1))
        cur = np.concatenate(new); allb.append(cur)
    b = np.concatenate(allb); b[:, 2] = np.maximum(b[:, 2], flat + b[:, 3] * .35)
    return b


def ball_mesh(b, sub=2):
    """One mesh of many balls (x, y, z, r)."""
    import bmesh
    bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1)
    v = np.array([q.co[:] for q in bm.verts]); f = np.array([[x.index for x in q.verts] for q in bm.faces]); bm.free()
    n = len(b)
    V = v[None] * b[:, None, 3:4] + b[:, None, :3]; F = f[None] + (np.arange(n) * len(v))[:, None, None]
    return V.reshape(-1, 3), F.reshape(-1, 3)


def cloud_body(balls, m, parent=None, voxel=.016, soft=.05, crisp=.09, name="cloud"):
    """Turns balls into real fog (a voxel volume) with a billowy edge."""
    V, F = ball_mesh(balls); src = fast(V, F, None, True, parent, name + "_src"); src.hide_render = True; src.hide_viewport = False
    vol = D.volumes.new(name); o = D.objects.new(name, vol); K.link(o, parent)
    md = o.modifiers.new("m2v", "MESH_TO_VOLUME"); md.object = src; md.resolution_mode = "VOXEL_SIZE"; md.voxel_size = voxel; md.density = 1.0; md.interior_band_width = soft
    if crisp:
        for sc, st in ((.17, crisp), (.055, crisp * .45)):
            t = D.textures.new("cl", "CLOUDS"); t.noise_scale = sc; t.noise_depth = 3
            dp = o.modifiers.new("disp", "VOLUME_DISPLACE"); dp.texture = t; dp.strength = st; dp.texture_map_mode = "LOCAL"; dp.texture_mid_level = (.5, .5, .5)
    vol.materials.append(m)
    return o


def fog(name, dens=60, rgb=(1, 1, 1), aniso=.35, glow=None, edge=(.0, .55), wisps=9, amount=.55):
    """Droplet fog: thick inside, torn at the edge."""
    n = Net(name); a = n.node("Attribute"); a.attribute_name = "density"; f = a.outputs["Fac"]
    w = n.noise(n.coord("Object"), wisps, 5, .62)
    q = n.math("SUBTRACT", f, n.math("MULTIPLY", n.math("SUBTRACT", 1.0, f), n.math("MULTIPLY", w, amount)))
    q = n.remap(q, *edge, 0, 1, True)
    s = n.node("VolumePrincipled"); s.inputs["Color"].default_value = (*rgb, 1); s.inputs["Anisotropy"].default_value = aniso
    s.inputs["Density Attribute"].default_value = ""; n.set(s.inputs["Density"], n.math("MULTIPLY", q, dens))
    if glow:
        s.inputs["Emission Color"].default_value = (*glow[0], 1); n.set(s.inputs["Emission Strength"], n.math("MULTIPLY", q, glow[1]))
    n.volume(s.outputs[0])
    return n


def fog_render(bounces=8, step=1.0, steps=256):
    c = bpy.context.scene.cycles; c.volume_bounces = bounces; c.max_bounces = max(c.max_bounces, bounces); c.volume_step_rate = step; c.volume_max_steps = steps


@prop("cloud", swing=14, ground=False, tags="white fluffy cumulus cloud", cam=dict(height=.7, look=(0, 0, .5)), fit=0.95, samples=48)
def cloud():
    relight(0, .25, .5, .25, .34); sun_lamp((-.95, -.30, .80), 8.6, 1.5, (1, .95, .87)); fog_render(9)
    cloud_body(cauliflower(5, .95, .55, .95), fog("cumulus", 90, (.992, .995, 1), glow=((.46, .62, .95), 4.0)).m, voxel=.0125, soft=.035)
    frame(1.25, .70, (0, 0, .50))


def streaks(n, box, length=(.09, .17), r=.0030, slant=.05, seed=1, m=None):
    """Falling drops drawn out to thin lines; the pattern repeats after one box height, so it can fall for ever."""
    g = np.random.default_rng(seed); w, d, h = box
    x, y, z = g.uniform(-w, w, n), g.uniform(-d, d, n), g.uniform(0, h, n); L = g.uniform(*length, n); q = r * g.uniform(.6, 1.35, n)
    x, y, z, L, q = (np.concatenate([a, a]) for a in (x, y, z, L, q)); z[n:] += h
    k = 5; a = TAU * np.arange(k) / k; N = 2 * n
    prof = [(0, .15), (.12, .9), (.30, 1.0), (1, .05)]                     # round nose, long thin tail
    V = np.zeros((N, len(prof), k, 3))
    for i, (t, w_) in enumerate(prof):
        V[:, i, :, 0] = (x + slant * (z + L * t))[:, None] + (q * w_)[:, None] * np.cos(a)
        V[:, i, :, 1] = y[:, None] + (q * w_)[:, None] * np.sin(a); V[:, i, :, 2] = (z + L * t)[:, None]
    F = grid_faces(len(prof), k, True)
    F = (F[None] + (np.arange(N) * len(prof) * k)[:, None, None]).reshape(-1, 4)
    o = fast(V.reshape(-1, 3), F, m, True, name="rain"); o.visible_shadow = False; o["nofit"] = 1
    return o


def rain_mat(top, bottom, rgb=(.70, .82, .95), power=.8, alpha=.62, fade=.35):
    n = Net("rain"); z = n.sep(n.node("NewGeometry").outputs["Position"])[2]
    a = n.math("MULTIPLY", n.remap(z, top, top - fade * .5, 0, alpha, True), n.remap(z, bottom, bottom + fade, 0, 1, True))
    g = n.shader(Base_Color=(.8, .88, .95), Roughness=.1, Emission_Color=rgb, Emission_Strength=power * .5)
    return n.surface(n.blend(a, n.clear(), g))


def storm_fog(name="storm"):
    return fog(name, 80, (.60, .65, .73), glow=((.34, .44, .64), 1.1), amount=.6)


@prop("cloud_rain", loop=True, frames=96, swing=5, ground=False, tags="dark rain cloud with falling rain", cam=dict(height=.3, look=(0, 0, 0)), fit=0.96, samples=48)
def cloud_rain():
    relight(.15, .4, .7, .3, .42); sun_lamp((-.8, -.45, .85), 6.0, 2, (.92, .96, 1)); fog_render(7)
    b = cauliflower(11, .95, .5, .82); b[:, 2] += .12
    cloud_body(b, storm_fog().m, voxel=.0135, soft=.04)
    H = 1.35; o = streaks(620, (.88, .34, H), (.10, .20), .0036, .05, 2, rain_mat(.30, -1.15))
    frame(1.25, 1.12, (0, 0, -.05))

    def anim(u):
        t = (6 * u) % 1.0
        o.location = (.05 * H * (1 - t) - .05 * H, 0, -1.35 - H * t + .0)
    return anim


def bolt_path(p0, p1, rnd, rough=.17, depth=7):
    pts = [Vector(p0), Vector(p1)]
    for _ in range(depth):
        new = [pts[0]]
        for a, b in zip(pts, pts[1:]):
            L = (b - a).length; m = (a + b) / 2
            m += Vector((rnd.gauss(0, 1), rnd.gauss(0, .5), rnd.gauss(0, .35))) * L * rough
            new += [m, b]
        pts = new
    return pts


def bolt(seed, top, end, m, glow, parent=None):
    """Lightning: main channel with side branches (thin glowing tubes) and the shine in the air around them."""
    from PIL import Image, ImageDraw, ImageFilter
    rnd = random.Random(seed); g = K.empty(parent=parent); lines = []
    main = bolt_path(top, end, rnd); lines.append((main, .0125, 1.0))
    for k in range(9):
        i = rnd.randrange(8, len(main) - 30); a = main[i]; left = (a.z - end[2])
        d = Vector((rnd.choice((-1, 1)) * rnd.uniform(.35, .95), rnd.uniform(-.3, .3), -rnd.uniform(.55, 1.0))).normalized() * left * rnd.uniform(.35, .75)
        br = bolt_path(a, a + d, rnd, .19, 6); lines.append((br, .0058, .5))
        if rnd.random() < .7:
            j = rnd.randrange(10, len(br) - 12); d2 = Vector((d.x * rnd.uniform(-.2, 1.6), 0, d.z * rnd.uniform(.4, .8))) * .55
            lines.append((bolt_path(br[j], br[j] + d2, rnd, .2, 5), .0034, .3))
    for pts, r, _ in lines:
        n = len(pts)
        K.tube([tuple(p) for p in pts], r, m, parent=g, smooth_path=False, radii=[1 - .75 * i / n for i in range(n)] if r < .01 else [1.1 - .3 * i / n for i in range(n)])
    S, W2 = 900, 1.4; im = Image.new("F", (S, S)); acc = np.zeros((S, S), np.float32)
    px = lambda p: ((p.x + W2) / (2 * W2) * S, (W2 - p.z) / (2 * W2) * S)                    # noqa: E731
    for rad, amp, wd in ((3, .9, 5), (12, 1.0, 9), (45, 2.0, 16)):
        im = Image.new("L", (S, S)); dr = ImageDraw.Draw(im)
        for pts, r, a in lines:
            dr.line([px(p) for p in pts], fill=int(255 * a), width=max(2, int(wd * a)))
        acc += np.asarray(im.filter(ImageFilter.GaussianBlur(rad)), np.float32) / 255 * amp
    al = np.clip(1 - np.exp(-acc * 1.3), 0, 1); al[:int((W2 - top[2] - .05) / (2 * W2) * S)] *= .0
    n = Net("boltglow"); t = n.node("TexImage"); t.image = K.to_image("boltglow", np.stack([al] * 3 + [np.ones_like(al)], -1)); t.image.colorspace_settings.name = "Non-Color"
    a = n.math("MULTIPLY", t.outputs[0], glow.outputs[0] if False else 1.0); k = n.value(1.0)
    n.surface(n.blend(n.math("MULTIPLY", a, k.outputs[0], clamp=True), n.clear(), n.emit(n.ramp(a, [(0, (.16, .20, 1)), (.6, (.42, .52, 1)), (1, (.85, .90, 1))]), 2.2)))
    q = K.quad(2 * W2, 2 * W2, (0, .06, 0), n.m, parent=g)
    for o in g.children:
        o.visible_shadow = False; o["nofit"] = 1
    return g, k


def thunder_fog():
    """Storm cloud: grey-white heads on top, a dark, almost slate-blue flat base, torn soft edges."""
    n = Net("thunder"); a = n.node("Attribute"); a.attribute_name = "density"; f = a.outputs["Fac"]; p = n.coord("Object"); z = n.sep(p)[2]
    w = n.noise(p, 7, 6, .66, dist=.4); w2 = n.noise(p, 23, 4, .6); torn = n.math("ADD", n.math("MULTIPLY", w, .60), n.math("MULTIPLY", w2, .30))
    q = n.remap(n.math("SUBTRACT", f, n.math("MULTIPLY", n.math("SUBTRACT", 1.0, f), torn)), .0, .70, 0, 1, True)
    h = n.math("ADD", z, n.math("MULTIPLY", n.math("SUBTRACT", w, .5), .30)); s = n.node("VolumePrincipled"); s.inputs["Density Attribute"].default_value = ""; s.inputs["Anisotropy"].default_value = .35
    n.set(s.inputs["Color"], n.ramp(n.remap(h, .18, 1.0, 0, 1), [(0, (.30, .33, .40)), (.25, (.46, .49, .57)), (.6, (.74, .77, .83)), (1, (.86, .88, .91))])); n.set(s.inputs["Density"], n.math("MULTIPLY", q, 62))
    s.inputs["Emission Color"].default_value = (.34, .43, .62, 1); n.set(s.inputs["Emission Strength"], n.math("MULTIPLY", q, n.remap(h, .15, .9, .22, .95)))
    n.volume(s.outputs[0]); return n


@prop("lightning", loop=True, frames=96, ground=False, tags="storm cloud with branching lightning bolts flashing", cam=dict(height=.2, look=(0, 0, 0)), fit=0.96, samples=48)
def lightning():
    relight(.10, .35, .55, .25, .30); sun_lamp((-.8, -.35, .9), 3.6, 2, (.80, .88, 1)); fog_render(7)
    b = cauliflower(23, .98, .52, .74, towers=11); b[:, 2] += .22
    cloud_body(b, thunder_fog().m, voxel=.0135, soft=.055, crisp=.075)
    m = Net("bolt"); m.surface(m.emit((.86, .90, 1), 14))
    bolts = [bolt(8, (.10, -.05, .34), (-.22, -.10, -1.22), m.m, m.out), bolt(31, (-.28, -.05, .34), (.38, -.10, -1.18), m.m, m.out)]
    lamps = [[K.point((x, y, z), 1, (.62, .70, 1), .08) for x, y, z in pos] for pos in (((.12, -.52, .10), (.10, -.1, .55), (.0, -.55, -.5)), ((-.30, -.52, .10), (-.30, -.05, .50), (.1, -.55, -.5)))]
    frame(1.25, 1.22, (0, 0, -.05))
    keys = [(0, 0), (.02, 1), (.05, .35), (.075, 1), (.12, .45), (.15, .9), (.22, .5), (.25, .75), (.38, .28), (.46, 0), (1, 0)]   # strike and flicker

    def anim(u):
        for i, ((g, k), ls) in enumerate(zip(bolts, lamps)):
            t = (u + .10 - .5 * i) % 1.0; p = float(np.interp(t, [a for a, _ in keys], [v for _, v in keys]))
            for o in g.children:
                o.hide_render = p < .02
            k.outputs[0].default_value = min(1, .25 + p) if p > .02 else 0
            for l_, e in zip(ls, (16, 26, 7)):
                l_.data.energy = e * p
    return anim


# ================================================================== rain on water
@prop("rain", loop=True, frames=96, ground=False, tags="heavy rain falling on water, ripples and splashes", cam=dict(height=2.7, look=(0, 0, .6)), fit=0.97, samples=40)
def rain():
    relight(.35, 1.2, 2.2, 1.0, .55)
    g = np.random.default_rng(3); nr, na = 210, 420
    R, A = np.meshgrid(np.linspace(0, 1, nr) ** .8, TAU * np.arange(na) / na, indexing="ij"); X, Y = 1.24 * R * np.cos(A), 1.05 * R * np.sin(A)
    hits = []
    for t in range(54):                                                          # x, y, moment, size
        a, q = g.uniform(0, TAU), .86 * math.sqrt(g.uniform(0, 1)); hits.append((1.24 * q * math.cos(a), 1.05 * q * math.sin(a), t / 54, g.uniform(.6, 1.2)))
    n = Net("water"); p = n.coord("Object"); q = n.vmath("LENGTH", n.vmath("MULTIPLY", p, (1 / 1.24, 1 / 1.05, 0)))
    edge = n.remap(n.math("ADD", q, n.math("MULTIPLY", n.math("SUBTRACT", n.noise(p, 4, 4, .6), .5), .16)), .70, .97, 1, 0, True)
    w_ = n.shader(Base_Color=n.ramp(n.noise(p, 1.6, 5, .6), [(.35, (.010, .026, .040)), (.65, (.020, .048, .068))]), Roughness=.05, IOR=1.33, Specular_IOR_Level=.7, Coat_Weight=.7, Coat_Roughness=.02,
                  Normal=n.bump(n.noise(p, 9, 4, .55), .22, .02))
    n.surface(n.blend(edge, n.clear(), w_))
    base = np.zeros_like(X) + .30; sx = np.ones_like(X); F = grid_faces(nr, na, True)
    w = fast(np.stack([X, Y, base], -1).reshape(-1, 3), F, n.m, True, name="water")
    me = w.data; m = rain_mat(2.15, .28, (.75, .87, 1), .9, .60, .10); H = 1.95
    o = streaks(330, (1.02, .62, H), (.13, .25), .0040, .03, 5, m)
    dm = K.glass("dropglass", (.86, .94, 1), .02, 1.33); drops = []; one = K.ico(.015, (0, 0, -1), dm, 2); one.hide_render = True; one["nofit"] = 1
    for i, (x, y, t0, s) in enumerate(hits):                                   # crown of droplets and the little jet
        for k in range(9):
            a = TAU * k / 8 + g.uniform(-.3, .3); jet = k == 8
            d = one.copy(); K.link(d); d.scale = (g.uniform(.5, 1.0) * s * (1.4 if jet else 1),) * 3; d["nofit"] = 1
            drops.append((d, x, y, t0, 0 if jet else g.uniform(.18, .34) * s, a, (1.25 if jet else g.uniform(.65, 1.0)) * s, .06 if jet else 0.0))
    frame(1.2, .97, (0, 0, .93))
    P3 = np.stack([X, Y, base], -1).astype(np.float32)

    def anim(u):
        z = np.zeros_like(X)
        for x, y, t0, s in hits:
            t = (u - t0) % 1.0                                                   # 3.2 seconds long
            if t < .42:
                r = np.hypot(X - x, Y - y); c = t * 1.35 + .01; amp = .036 * s * math.exp(-t * 7.5) * min(1, t / .012)
                z += amp * np.cos((r - c) * 66) * np.exp(-((r - c) / (.045 + .20 * t)) ** 2) / np.sqrt(1 + 6 * r)
                if t < .05:
                    z += .06 * s * math.sin(t / .05 * PI) * np.exp(-(r / .022) ** 2) - .02 * s * (1 - t / .05) * np.exp(-(r / .05) ** 2)
        P3[..., 2] = base + z
        me.vertices.foreach_set("co", P3.ravel()); me.update()
        k = (6 * u) % 1.0; o.location = (-.03 * H * k, 0, .28 - H * k)
        for d, x, y, t0, vr, a, vz, late in drops:
            t = ((u - t0) % 1.0) - late; T_ = .16
            h = vz * 2.1 * t - 9.0 * 1.5 * t * t
            on = 0 < t < T_ and h > -.005; d.hide_render = not on
            d.location = (x + vr * 1.1 * t * math.cos(a), y + vr * 1.1 * t * math.sin(a), .30 + h) if on else (x, y, .1)
    return anim


# ================================================================== snow crystal
def hexbar(a, b, w0, w1, t, ridge=1.0):
    """Flat ice needle from a to b (2-D points) with a ridge along the middle and bevelled sides: verts, faces."""
    a, b = np.array(a, float), np.array(b, float); d = b - a; L = np.hypot(*d); d /= L; n = np.array([-d[1], d[0]])
    st = [(0, w0), (L * .5, (w0 * .52 + w1 * .48) * 1.06), (L - w1 * .9, w1), (L, w1 * .06)]
    V = []
    for s, w in st:
        c = a + d * s; k = min(1, w / w0 * 1.3)
        for q, z in ((-1, 0), (-.62, .62), (-.12, 1 * ridge), (.12, 1 * ridge), (.62, .62), (1, 0), (.62, -.62), (-.62, -.62)):
            p = c + n * q * w; V.append((p[0], z * t * k, p[1]))
    F = []
    for i in range(len(st) - 1):
        for k in range(8):
            F.append((i * 8 + k, i * 8 + (k + 1) % 8, (i + 1) * 8 + (k + 1) % 8, (i + 1) * 8 + k))
    F += [(7, 6, 5, 4), (7, 4, 3, 0), (3, 2, 1, 0)]; e = (len(st) - 1) * 8; F += [(e + 4, e + 5, e + 6, e + 7), (e, e + 3, e + 4, e + 7), (e, e + 1, e + 2, e + 3)]
    return V, F


def flake(seed, m, parent=None, size=1.0):
    """Six-armed snow crystal: every arm grows the same branches, longest in the middle, with small plates and ridges."""
    r = random.Random(seed); bars = []; t = .026
    bars.append(((0, .0), (0, .985), .036, .022))
    n = 9
    for i in range(n):
        y = .17 + .74 * i / (n - 1) + r.uniform(-.010, .010); ln = (.05 + .335 * math.sin(PI * min(1, (i + .8) / (n + .2)) ** .85) ** 1.1) * r.uniform(.72, 1.12) * (1.0 if i % 2 else .66)
        for sd in (-1, 1):
            e = (sd * ln * math.sin(PI / 3), y + ln * math.cos(PI / 3)); bars.append(((0, y), e, .0215, .0135))
            for j in range(1, int(ln / .082)):                                   # twigs on the branches
                f = j * .082 / ln + .12
                if f > .86:
                    break
                q = (e[0] * f, y + (e[1] - y) * f); l2 = .060 * (1.25 - f) * r.uniform(.8, 1.2) * min(1.4, ln / .16)
                bars.append((q, (q[0], q[1] + l2), .0135, .0085)); bars.append((q, (q[0] + sd * l2 * .866, q[1] - l2 * .5), .0135, .0085))
    o = K.empty(parent=parent, name="flake"); Vs, Fs, k = [], [], 0
    for a in range(6):
        c, s = math.cos(a * PI / 3), math.sin(a * PI / 3)
        for p, q, w0, w1 in bars:
            V, F = hexbar(p, q, w0, w1, t * (.6 + .4 * w0 / .03))
            Vs += [((x * c - z * s) * size, y * size, (x * s + z * c) * size) for x, y, z in V]; Fs += [tuple(i + k for i in f) for f in F]; k += len(V)
    for rad, th in ((.155, .017), (.095, .026)):                                  # the plate in the middle, in two steps
        for sg in (1,):
            ring = [(rad * math.cos(PI / 3 * i + PI / 2) * size, rad * math.sin(PI / 3 * i + PI / 2) * size) for i in range(6)]
            h = K.extrude(ring, 2 * th * size, m, .006 * size, (0, 0, 0), (PI / 2, 0, 0), o)
    K.mesh_obj("arms", Vs, Fs, m, 20, .0022 * size, 2, parent=o)
    return o


@prop("snow", swing=22, yaw=-6, ground=False, tags="macro photo of a real snow crystal, clear ice", cam=dict(height=1.25, look=(0, 0, 1)), fit=0.93, samples=56)
def snow():
    relight(.55, .8, 1.5, .8, .75)
    n = Net("ice"); p = n.coord("Object"); f = n.noise(p, 16, 5, .6); r = n.vmath("LENGTH", p)
    lw = n.node("LayerWeight"); lw.inputs[0].default_value = .42
    b = n.bump(f, .25, .006)
    ice = n.shader(Base_Color=n.mix(lw.outputs[1], (.40, .70, .98), (1, 1, 1)), Roughness=n.remap(f, .3, .7, .05, .22), IOR=1.31, Transmission_Weight=.35, Subsurface_Weight=.0, Coat_Weight=.8, Coat_Roughness=.05, Normal=b,
                   Emission_Color=(.55, .80, 1), Emission_Strength=n.remap(lw.outputs[1], .3, .9, .03, .42))
    n.surface(n.blend(n.ramp(lw.outputs[1], [(0, .30), (.25, .46), (.60, .95), (1, 1)]), n.clear(), ice))
    g = K.empty((0, 0, 1)); g.rotation_euler = (math.radians(-10), math.radians(9), 0)
    flake(6, n.m, g)
    frame(1.02)


# ================================================================== wind
@prop("wind", loop=True, frames=96, yaw=-24, ground=True, tags="cloth windsock blowing in strong wind with flying leaves and dust", cam=dict(height=1.5, look=(0, 0, 1)), fit=0.94, samples=44)
def wind():
    K.cyl(.021, 1.56, (-.92, 0, .78), K.mat("galvpole", (.55, .57, .60), .9, .36, wear=.10), verts=48)
    K.cyl(.035, .03, (-.92, 0, 1.565), K.steel(), verts=48); K.cyl(.10, .045, (-.92, 0, .0225), K.steel(), verts=64); K.cyl(.045, .10, (-.92, 0, .08), K.steel(), verts=48)
    for a in range(4):
        K.bolt((-.92 + .073 * math.cos(a * PI / 2 + .7), .073 * math.sin(a * PI / 2 + .7), .053), .012, "Z")
    R0, L, xm, zm = .235, 1.66, -.80, 1.30
    K.torus(R0, .011, (xm, 0, zm), K.steel(), "X"); K.tube([(-.92, 0, zm + .15), (-.87, 0, zm + .20), (xm, 0, zm + R0)], .009, K.steel()); K.tube([(-.92, 0, zm - .15), (-.87, 0, zm - .20), (xm, 0, zm - R0)], .009, K.steel())
    nx, na = 300, 176; s = np.linspace(0, 1, nx)[:, None]; a = (TAU * np.arange(na) / na)[None]
    # thin woven nylon: faded colour, dirt, double stitched seams, light shines through
    n = Net("cloth"); p = n.coord("UV"); uv = n.sep(p); t = n.math("MULTIPLY", uv[0], 5.0); st = n.math("GREATER_THAN", n.math("FRACT", n.math("MULTIPLY", t, .5)), .5)
    dirt = n.noise(n.vmath("MULTIPLY", p, (5, 4, 1)), 1.6, 7, .68); streak = n.noise(n.vmath("MULTIPLY", p, (3, 26, 1)), 1.0, 5, .62); fade = n.noise(n.vmath("MULTIPLY", p, (2, 2, 1)), 1.3, 3)
    col = n.mix(st, n.mix(n.remap(fade, .35, .65, 0, 1), (.74, .125, .018), (.80, .20, .055)), (.70, .69, .655))
    near = n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", n.math("ADD", t, .5)), .5)); band = n.remap(near, .042, .052, 1, 0, True)                                                 # overlap of two pieces of cloth
    stitch = n.math("MULTIPLY", n.math("LESS_THAN", n.math("ABSOLUTE", n.math("SUBTRACT", near, .034)), .0065), n.math("GREATER_THAN", n.math("SINE", n.math("MULTIPLY", uv[1], 900)), -.45))
    hem = n.remap(uv[0], .975, .979, 0, 1, True); length_ = n.remap(n.math("ABSOLUTE", n.math("SUBTRACT", uv[1], .62)), .006, .009, 1, 0, True)                                             # the seam along the tube
    thick = n.math("MAXIMUM", n.math("MAXIMUM", band, hem), length_)
    col = n.mix(1, col, n.remap(dirt, .3, .7, .74, 1.06), "MULTIPLY"); col = n.mix(1, col, n.remap(streak, .3, .7, .86, 1.05), "MULTIPLY"); col = n.mix(n.math("MULTIPLY", thick, .22), col, (.16, .06, .03)); col = n.mix(n.math("MULTIPLY", stitch, .55), col, (.86, .82, .74))
    w1, w2 = (n.math("SINE", n.math("MULTIPLY", c_, k_)) for c_, k_ in ((uv[0], 2100), (uv[1], 1900))); weave = n.math("MULTIPLY", w1, w2)
    cr = n.noise(n.vmath("MULTIPLY", p, (9, 20, 1)), 1.3, 6, .62, dist=.6)                                                                                                                     # small creases
    nr = n.bump(n.math("ADD", n.math("ADD", n.math("MULTIPLY", cr, 1.0), n.math("MULTIPLY", weave, .04)), n.math("ADD", n.math("MULTIPLY", thick, .16), n.math("MULTIPLY", stitch, .10))), .42, .014)
    df = n.shader(Base_Color=col, Roughness=.92, Specular_IOR_Level=.12, Normal=nr); tl = n.node("BsdfTranslucent"); n.set(tl.inputs[0], n.mix(1, col, (1.0, .90, .80), "MULTIPLY")); n.set(tl.inputs[1], nr)
    n.surface(n.blend(n.remap(thick, 0, 1, .44, .20), df, tl.outputs[0]))
    S2 = np.repeat(s, na, 1); A2 = np.repeat(a, nx, 0); U = np.stack([S2, A2 / TAU], -1).reshape(-1, 2)
    sock = fast(np.zeros((nx * na, 3)), grid_faces(nx, na, True), n.m, True, name="sock", uv=U); me = sock.data; sock["nofit"] = 1
    pan = (S2 * 5) % 1.0; near_ = np.minimum(pan, 1 - pan) / 5; sew = np.exp(-(near_ / .007) ** 2) * (S2 > .02); puck = np.exp(-(near_ / .030) ** 2); which = np.round(S2 * 5)

    def cloth(u):
        """Air-filled cloth: waves run down the tube and grow, folds gather at the seams, the free end whips."""
        g = S2 ** 1.3; ph = TAU * (S2 * 1.25 - 5 * u)
        zc = zm - .075 * S2 ** 1.5 + .040 * g * np.sin(ph) + .024 * g * np.sin(TAU * (S2 * 2.6 - 9 * u) + 1) + .010 * S2 ** 3 * np.sin(TAU * (S2 * 4.5 - 14 * u)); yc = .045 * g * np.sin(TAU * (S2 * 1.1 - 4 * u) + 2) + .020 * g * np.sin(TAU * (S2 * 2.9 - 8 * u))
        r = R0 * (1 - .37 * S2) * (1 + .030 * np.sin(PI * pan) - .035 * sew)
        f1 = np.sqrt(np.sin(3.5 * A2 + 2.0 * S2 + .9 * np.sin(TAU * (S2 * 1.4 - 3 * u))) ** 2 + .012); f2 = np.sqrt(np.sin(5.5 * A2 - 5.0 * S2 + 1.2 * np.sin(TAU * (S2 * 1.9 - 5 * u) + 2) + 1) ** 2 + .02)      # sharp folds
        r = r * (1 + (.030 + .095 * S2 ** 1.2) * (f1 - .64) + (.012 + .055 * S2) * (f2 - .64) + .016 * puck * np.sin(23 * A2 + 2.4 * which) * (.4 + S2) + .045 * S2 ** 3 * np.sin(2 * A2 + TAU * (S2 * 3 - 11 * u)))
        r = np.where(S2 < .02, R0 * 1.005, r); flat = 1 - .15 * S2 * (1 + .7 * np.sin(ph + 1)); m = np.clip(S2 / .05, 0, 1); r = R0 * 1.005 * (1 - m) + r * m
        co = np.stack([xm + L * S2 * .97 + .020 * S2 ** 2 * np.sin(3 * A2 + TAU * 6 * u), yc + r * np.cos(A2) * (2 - flat), zc + r * np.sin(A2) * flat], -1).astype(np.float32)
        me.vertices.foreach_set("co", co.ravel()); me.update()
    # leaves torn along by the wind; every one is hidden at the moment it starts again
    rnd = random.Random(12); lm = Net("windleaf"); oi = lm.node("ObjectInfo"); lu = lm.sep(lm.coord("UV")); mid = lm.math("ABSOLUTE", lm.math("SUBTRACT", lu[1], .5))
    lc = lm.ramp(oi.outputs["Random"], [(0, (.22, .27, .045)), (.3, (.40, .30, .045)), (.55, (.46, .20, .035)), (.8, (.24, .105, .035)), (1, (.13, .21, .035))]); vein = lm.math("SINE", lm.math("MULTIPLY", lm.math("SUBTRACT", lu[0], lm.math("MULTIPLY", mid, .5)), 62))
    lc = lm.mix(1, lc, lm.remap(lm.noise(lm.coord("Object"), 22, 5, .65), .3, .7, .60, 1.25), "MULTIPLY"); lc = lm.mix(lm.remap(mid, .012, .03, .55, 0, True), lc, (.52, .44, .20)); lt = lm.node("BsdfTranslucent"); lm.set(lt.inputs[0], lc)
    lm.surface(lm.blend(.35, lm.shader(Base_Color=lc, Roughness=.6, Specular_IOR_Level=.3, Normal=lm.bump(vein, .25, .004)), lt.outputs[0]))
    lx, lw = np.linspace(0, 1, 15), np.linspace(-1, 1, 7); LX, LW = np.meshgrid(lx, lw, indexing="ij"); half = .27 * np.sin(PI * LX ** .80) ** .85 * (1 - .25 * LX) + .008; leaves = []
    for k in range(15):
        bend, cup = rnd.uniform(.10, .34) * rnd.choice((-1, 1)), rnd.uniform(.25, .7); V = np.stack([LX - .5, LW * half, bend * np.sin(PI * LX) + cup * (LW * half) ** 2 * 2.2 + .02 * np.sin(9 * LX + 3 * LW)], -1).reshape(-1, 3)
        o = fast(V, grid_faces(15, 7), lm.m, True, name="leaf", uv=np.stack([LX, (LW + 1) / 2], -1).reshape(-1, 2)); o["nofit"] = 1; K.tube([(-.50, 0, 0), (-.62, .01, .01), (-.72, .03, .04)], .012, lm.m, parent=o)["nofit"] = 1
        ax = Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-.4, .4))).normalized()
        leaves.append((o, rnd.choice((2, 2, 3)), (k + rnd.uniform(0, .8)) / 15, .16 + 1.62 * ((k * 7) % 15) / 14 + rnd.uniform(-.05, .05), rnd.uniform(-.60, -.28) if k % 3 else rnd.uniform(.35, .6), rnd.uniform(.04, .12), rnd.uniform(0, TAU), rnd.uniform(.095, .150), ax, rnd.uniform(5, 11), rnd.uniform(0, 6)))
    # grains of dust drawn out by their speed, and thin veils of dust and mist that stream past
    g = np.random.default_rng(3); J = 230; jt, jy = g.uniform(0, 1, J), g.uniform(-.7, .6, J); jz = .05 + 1.75 * g.uniform(0, 1, J) ** 1.7; js = g.integers(2, 5, J); jr = g.uniform(.0010, .0026, J); jl = g.uniform(.007, .022, J); jp = g.uniform(0, 6, J); ib, if_ = ball_mesh(np.array([[0, 0, 0, 1.]]), 1)
    dust = fast(np.zeros((J * len(ib), 3)), (if_[None] + (np.arange(J) * len(ib))[:, None, None]).reshape(-1, 3), K.mat("dustgrain", (.50, .41, .29), 0, .9, alpha=.55), True, name="dust"); dust["nofit"] = 1; dust.visible_shadow = False
    veils = []
    for k, (y_, z0, z1, amt, seed, sp) in enumerate(((-.60, -.02, .95, .30, 1.0, 3.2), (.50, .0, 1.35, .30, 5.0, 2.6), (.62, .75, 1.95, .20, 9.0, 3.6))):
        m = Net(f"veil{k}"); q = m.sep(m.coord("UV")); ck = m.value(); x, h = q[0], q[1]
        rise = m.math("ADD", h, m.math("MULTIPLY", m.math("SUBTRACT", m.noise(m.comb(m.math("MULTIPLY", x, 2.4), seed, 0), 1, 2), .5), .35))

        def gust(sx, sz, det, off):                                               # the pattern slides along; two copies change places so that it closes
            parts = []
            for o_ in (0.0, -1.0):
                cx_ = m.math("SUBTRACT", m.math("MULTIPLY", x, sx), m.math("MULTIPLY", m.math("ADD", ck.outputs[0], o_), sp * sx / 2)); parts.append(m.math("SUBTRACT", m.noise(m.comb(cx_, m.math("MULTIPLY", rise, sz), seed + off), 1, det, .60, dist=.35), .5))
            return m.math("ADD", .5, m.math("ADD", m.math("MULTIPLY", parts[0], m.math("SQRT", m.math("SUBTRACT", 1.0, ck.outputs[0], clamp=True))), m.math("MULTIPLY", parts[1], m.math("SQRT", ck.outputs[0]))))
        body = m.math("MULTIPLY", m.remap(gust(2.6, 3.2, 5, 0), .42, .72, 0, 1, True), m.remap(gust(3.4, 17, 5, 3), .30, .70, .25, 1, True))
        mask = m.math("MULTIPLY", m.math("MULTIPLY", m.remap(x, 0, .22, 0, 1, True), m.remap(x, .78, 1, 1, 0, True)), m.math("MULTIPLY", m.remap(h, 0, .20, 0, 1, True), m.remap(h, .55, 1, 1, 0, True)))
        m.surface(m.blend(m.math("MULTIPLY", m.math("MULTIPLY", body, mask), amt, clamp=True), m.clear(), m.emit((.80, .77, .70) if z0 < .5 else (.84, .89, .95), .80)))
        x0_ = -.84 if y_ < 0 else -1.25                                             # the front one leaves the pole free
        o = fast([(x0_, y_, z0), (1.30, y_, z0), (1.30, y_, z1), (x0_, y_, z1)], [(0, 1, 2, 3)], m.m, False, name="veil", uv=[(0, 0), (1, 0), (1, 1), (0, 1)]); o["nofit"] = 1; o.visible_shadow = o.visible_glossy = o.visible_diffuse = False; veils.append(ck)
    frame(1.18, .92, (0, 0, .92))

    def anim(u):
        cloth(u)
        for ck in veils:
            ck.outputs[0].default_value = u % 1.0
        for o, sp, t0, z0, y0, am, ph, sz, ax, spin, r0 in leaves:
            t = (sp * u + t0) % 1.0; k = min(1.0, t / .06, (1 - t) / .06); o.scale = (max(1e-4, sz * k),) * 3
            o.location = (-1.22 + 2.44 * t, y0 + .06 * math.sin(9 * t + ph), max(.07, z0 + am * math.sin(TAU * 1.2 * t + ph) + .02 * math.sin(TAU * 3.3 * t))); o.rotation_mode = "QUATERNION"; o.rotation_quaternion = Matrix.Rotation(r0 + spin * t, 4, ax).to_quaternion()
        t = (js * u + jt) % 1.0; k = np.clip(np.minimum(t, 1 - t) / .10, 0, 1); c = np.stack([-1.2 + 2.4 * t, jy, jz + .035 * np.sin(8 * t + jp)], -1); v = ib[None] * np.stack([jl * k, jr * k, jr * k], -1)[:, None] + 1e-6
        dust.data.vertices.foreach_set("co", (c[:, None] + v).astype(np.float32).ravel()); dust.data.update()
    return anim


# ================================================================== plants
def frames_along(P):
    """Side and up vectors along a path of points (n, 3)."""
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9
    ref = np.array([.3, .9, .1]) if abs(T[0] @ np.array([.3, .9, .1])) < .9 else np.array([1., 0, 0])
    N = np.empty_like(T); v = ref
    for i, t in enumerate(T):                                                    # no twisting
        v = v - t * (v @ t); v = v / (np.linalg.norm(v) + 1e-9); N[i] = v
    return T, N, np.cross(T, N)


class Wood:
    """Collects branches and turns them into one mesh."""

    def __init__(self):
        self.V, self.F, self.U, self.n = [], [], [], 0

    def limb(self, P, R, k=8, grooves=0.0, seed=0):
        P, R = np.asarray(P, float), np.asarray(R, float); _, N, B = frames_along(P); a = TAU * np.arange(k) / k
        r = np.repeat(R[:, None], k, 1)
        if grooves:
            g = np.random.default_rng(seed).uniform(0, 6, 6); s = np.arange(len(P))[:, None] * .10
            r = r * (1 + grooves * (np.sin(5 * a + g[0] + .8 * np.sin(s + g[1])) * .6 + np.sin(9 * a + g[2] - s * .7) * .4 + .5 * np.sin(17 * a + g[3] + np.sin(s * 2))))
        V = P[:, None] + N[:, None] * (np.cos(a) * r)[..., None] + B[:, None] * (np.sin(a) * r)[..., None]
        self.V.append(V.reshape(-1, 3)); self.F.append(grid_faces(len(P), k, True) + self.n); self.n += len(P) * k

    def mesh(self, m, parent=None, name="wood"):
        return fast(np.concatenate(self.V), np.concatenate(self.F), m, True, parent, name)


def bark_mat(name="bark", a=(.085, .058, .038), b=(.23, .175, .125), scale=1.0):
    n = Net(name); p = n.coord("Object"); q = n.vmath("MULTIPLY", p, (34 * scale, 34 * scale, 6.5 * scale))
    f = n.noise(q, 1, 7, .68, dist=.7); v = n.voronoi(n.vmath("ADD", q, n.vmath("SCALE", n.comb(f, f, f), scale=1.2)), 1.0, "DISTANCE_TO_EDGE")
    h = n.math("ADD", n.remap(v, 0, .25, 0, 1), n.math("MULTIPLY", f, .8)); g = n.noise(p, 5, 4, .6)
    col = n.mix(n.remap(h, .3, 1.5, 0, 1), a, b); col = n.mix(n.remap(g, .55, .75, 0, .40), col, (.10, .125, .055))
    return n.surface(n.shader(Base_Color=col, Roughness=.92, Specular_IOR_Level=.2, Normal=n.bump(h, .9, .016 / scale)))


def leaf_mat(name, stops, trans=.35, gloss=.42):
    """Leaf: glossy on top, light shines through; colour changes from leaf to leaf (attribute "tone" 0..1)."""
    n = Net(name); a = n.node("Attribute"); a.attribute_name = "tone"; c = n.ramp(a.outputs["Fac"], stops)
    s = n.shader(Base_Color=c, Roughness=gloss, Specular_IOR_Level=.35)
    t = n.node("BsdfTranslucent"); n.set(t.inputs[0], n.mix(1, c, (1.5, 1.7, .55), "MULTIPLY"))
    return n.surface(n.blend(trans, s, t.outputs[0]))


def scatter_leaves(pos, nrm, size, m, seed=1, aspect=.46, droop=.35, name="leaves", tone=None, parent=None):
    """Thousands of small folded leaves at points pos, looking along nrm."""
    g = np.random.default_rng(seed); n = len(pos)
    ys = np.array([0, .22, .5, .78, 1.0]); ws = np.array([.04, .80, 1.0, .62, .02]) * aspect; V = []
    for y, w in zip(ys, ws):
        for sd in (-1, 0, 1):
            V.append((sd * w * .5, y, abs(sd) * .14 * w - .16 * y * y))
    V = np.array(V); F = grid_faces(5, 3)
    d = nrm + g.normal(0, .55, (n, 3)); d[:, 2] -= droop; d /= np.linalg.norm(d, axis=1)[:, None]          # leaf direction
    up = np.array([0, 0, 1.]) + g.normal(0, .45, (n, 3)) + .35 * nrm; x = np.cross(d, up); x /= np.linalg.norm(x, axis=1)[:, None] + 1e-9; z = np.cross(x, d)
    s = size * g.uniform(.65, 1.2, n)[:, None, None]
    W = pos[:, None] + (V[None, :, 0, None] * x[:, None] + V[None, :, 1, None] * d[:, None] + V[None, :, 2, None] * z[:, None]) * s
    t = np.clip(g.normal(.45, .20, n) + (0 if tone is None else tone), 0, 1)
    return fast(W.reshape(-1, 3), (F[None] + (np.arange(n) * 15)[:, None, None]).reshape(-1, 4), m, True, parent, name, attr={"tone": np.repeat(t, 15)})


def grass(n, r, h, seed=1, m=None, y0=0.0, parent=None, falloff=1.0, hole=0.0):
    g = np.random.default_rng(seed); a = g.uniform(0, TAU, n); q = hole + (r - hole) * np.sqrt(g.uniform(0, 1, n)) ** falloff
    p = np.stack([q * np.cos(a), q * np.sin(a), np.full(n, y0)], -1); L = h * g.uniform(.35, 1.1, n) * (1 - .55 * (q / r) ** 3)
    b = g.uniform(0, TAU, n); bend = g.uniform(.1, .75, n); w = h * g.uniform(.030, .060, n)
    fx = np.stack([np.cos(b), np.sin(b), np.zeros(n)], -1); sx = np.stack([-np.sin(b), np.cos(b), np.zeros(n)], -1); V = []
    for t, k in ((0, 1), (.4, .85), (.75, .5), (1, .04)):
        c = p + fx * (bend * L * t * t)[:, None]; c[:, 2] += L * t * (1 - .25 * bend * t)
        V += [c - sx * (w * k)[:, None], c + sx * (w * k)[:, None]]
    V = np.stack(V, 1); F = grid_faces(4, 2)
    return fast(V.reshape(-1, 3), (F[None] + (np.arange(n) * 8)[:, None, None]).reshape(-1, 4), m, True, parent, "grass", attr={"tone": np.repeat(g.uniform(0, 1, n), 8)})


def grass_mat():
    return leaf_mat("grass", [(0, (.050, .095, .012)), (.5, (.095, .165, .022)), (.85, (.17, .22, .045)), (1, (.30, .27, .11))], .35, .5)


@prop("tree", swing=14, tags="big broadleaf tree with thousands of leaves", cam=dict(height=1.35, look=(0, 0, 1)), fit=0.96, samples=44)
def tree():
    relight(.35, .7, .9, .5, .40); sun_lamp((-.75, -.65, .95), 5.4, 1.2, (1, .93, .82))
    rnd = np.random.default_rng(12); W = Wood(); tips = []; C, Rx, Rz = np.array([0, 0, 1.30]), .96, .82

    def grow(p, d, L, r, depth):
        n = 7 if depth < 3 else 5; P = [p]; q = p.copy()
        for i in range(n):
            out = (q - C) / np.array([Rx, Rx, Rz]); e = np.linalg.norm(out)
            d = d + rnd.normal(0, .13, 3) + np.array([0, 0, .05]) - (out / (e + 1e-6)) * max(0, e - .82) * 1.2; d /= np.linalg.norm(d)
            q = q + d * L / n; P.append(q.copy())
        rr = np.linspace(r, r * .66, n + 1); W.limb(P, rr, (12, 10, 8, 6, 5, 4, 4, 3)[min(depth, 7)], .04 if depth < 2 else 0)
        if depth >= 4:
            tips.extend((P[i], d.copy(), depth) for i in range(1, n + 1))
        if depth >= 6:
            return
        k = 3 if depth < 4 else (3 if rnd.random() < .55 else 2)
        a0 = rnd.uniform(0, TAU); _, N, B = frames_along(np.array(P))
        for j in range(k):
            a = a0 + TAU * j / k + rnd.uniform(-.4, .4); sp = rnd.uniform(.42, .85) if j else rnd.uniform(.12, .40)
            nd = d * math.cos(sp) + (N[-1] * math.cos(a) + B[-1] * math.sin(a)) * math.sin(sp)
            grow(P[-1], nd, L * rnd.uniform(.68, .86), r * .66 * (.86 if j == 0 else rnd.uniform(.60, .78)), depth + 1)
        if depth in (1, 2, 3):                                                   # a side branch from the middle
            i = rnd.integers(3, 6) if depth < 3 else 3; a = rnd.uniform(0, TAU)
            grow(P[i], d * .5 + (N[i] * math.cos(a) + B[i] * math.sin(a)) * .85, L * .72, r * .46, depth + 2)
    z = np.linspace(0, .60, 26); bend = .035 * np.sin(z * 5); trunk = np.stack([bend, .02 * np.sin(z * 7), z], -1)
    W.limb(trunk, .066 * (1 + 1.1 * np.exp(-z / .055)) * (1 - .22 * z / .6), 64, .055, 3)
    for a in np.linspace(0, TAU, 6)[:-1] + .4:                                    # roots
        t = np.linspace(0, 1, 9); W.limb(np.stack([(.05 + .16 * t) * np.cos(a + .5 * t), (.05 + .16 * t) * np.sin(a + .5 * t), .055 * (1 - t) ** 2 - .012 * t], -1), .030 * (1 - .75 * t), 10, .05)
    top = trunk[-1]
    for j in range(5):
        a = TAU * j / 5 + .5; sp = (.66, .78, .60, .74, .10)[j]
        grow(top - np.array([0, 0, .02]), np.array([math.cos(a) * math.sin(sp), math.sin(a) * math.sin(sp), math.cos(sp)]), .40, .040 if j < 4 else .046, 1)
    W.mesh(bark_mat())
    P = np.array([t[0] for t in tips]); d_ = np.array([t[1] for t in tips]); per = max(1, int(46000 / len(P)))
    P = np.repeat(P, per, 0) + rnd.normal(0, .032, (len(P) * per, 3)); d_ = np.repeat(d_, per, 0)
    o = P - C; o /= np.linalg.norm(o, axis=1)[:, None]; e = np.linalg.norm((P - C) / np.array([Rx, Rx, Rz]), axis=1)
    m = leaf_mat("leaves", [(0, (.018, .050, .010)), (.35, (.036, .092, .014)), (.65, (.070, .145, .020)), (.9, (.135, .205, .030)), (1, (.22, .25, .05))], .32, .45)
    scatter_leaves(P, .5 * d_ + .7 * o, .058, m, 4, .52, .30, tone=(e - .75) * .55)
    gm = grass_mat(); grass(5200, .46, .085, 2, gm, falloff=1.25)
    for q in D.objects:
        if q.name.startswith(("leaves", "wood", "grass")):
            q["nofit"] = 1
    a, b = np.percentile(P, .2, axis=0), np.percentile(P, 99.8, axis=0); h = b[2] + .05; frame(max(abs(a[0]), b[0]) + .13, (h + .10) / 2, (0, 0, (h + .10) / 2))


def leaf_shape(L, w, fold=.22, curl=.55, wave=.02, seed=0, nu=15, nv=26):
    """Broad leaf growing along +y from the origin: verts, faces, uv."""
    g = np.random.default_rng(seed); u, v = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(0, 1, nv))
    half = w * np.sin(PI * v ** .72) ** .80 * (1 - .18 * v); half = np.maximum(half, w * .02); x = u * half
    y = L * v; z = np.abs(x) * fold * (1 - .3 * v); ang = curl * v ** 1.4
    r = L / max(curl, 1e-3); z = z - L * .5 * curl * v ** 2.2; z = z + wave * w * 4 * np.sin(v * 21 + u * 2 + g.uniform(0, 6)) * np.abs(u) ** 2 - .10 * w * np.abs(np.sin((v * 9 - np.abs(u) * 1.3) * PI)) * (1 - np.abs(u)) * .22
    y = y - L * .10 * curl * v ** 3
    return np.stack([x, y, z], -1).reshape(-1, 3), grid_faces(nv, nu), np.stack([(u + 1) / 2, v], -1).reshape(-1, 2)


def broad_leaf_mat(name="broadleaf", dark=(.030, .105, .016), light=(.095, .215, .030)):
    n = Net(name); u, v, _ = n.sep(n.coord("UV")); a = n.math("ABSOLUTE", n.math("SUBTRACT", n.math("MULTIPLY", u, 2), 1))
    mid = n.remap(a, .015, .055, 1, 0, True); f = n.math("FRACT", n.math("SUBTRACT", n.math("MULTIPLY", v, 9), n.math("MULTIPLY", a, 1.9)))
    side = n.math("MULTIPLY", n.remap(n.math("ABSOLUTE", n.math("SUBTRACT", f, .5)), .43, .50, 0, 1, True), n.remap(a, .75, 1, 1, 0))
    vein = n.math("MAXIMUM", mid, n.math("MULTIPLY", side, .75)); p = n.coord("Object"); g = n.noise(n.vmath("ADD", p, (0, 0, 0)), 9, 5, .6)
    tn = n.node("Attribute"); tn.attribute_name = "tone"; net = n.voronoi(n.comb(n.math("MULTIPLY", u, 26), n.math("MULTIPLY", v, 40), 0), 1.0, "DISTANCE_TO_EDGE")
    base = n.mix(n.math("ADD", n.math("MULTIPLY", tn.outputs["Fac"], .75), n.remap(g, .3, .7, -.12, .18), clamp=True), dark, light)
    col = n.mix(n.math("MULTIPLY", vein, .62), base, (.26, .38, .10)); col = n.mix(1, col, n.remap(net, 0, .12, .86, 1), "MULTIPLY")
    h = n.math("ADD", n.math("MULTIPLY", vein, -.8), n.math("MULTIPLY", n.remap(net, 0, .2, 0, 1), .22))
    s = n.shader(Base_Color=col, Roughness=.36, Specular_IOR_Level=.42, Normal=n.bump(h, .55, .010)); t = n.node("BsdfTranslucent"); n.set(t.inputs[0], n.mix(1, col, (1.5, 1.8, .5), "MULTIPLY"))
    return n.surface(n.blend(.30, s, t.outputs[0]))


@prop("plant", swing=18, yaw=-10, tags="young green plant with broad leaves in a clay pot", cam=dict(height=2.5, look=(0, 0, .9)), fit=0.93, samples=48)
def plant():
    relight(1, 1, 1, 1, .5)
    # clay pot
    n = Net("clay"); p = n.coord("Object"); f = n.noise(p, 3.2, 8, .68); q = n.noise(n.vmath("MULTIPLY", p, (2, 2, 60)), 1, 3, .6); z = n.sep(p)[2]
    col = n.ramp(f, [(.30, (.33, .115, .052)), (.55, (.47, .175, .080)), (.75, (.58, .27, .15))]); lime = n.math("MULTIPLY", n.remap(n.noise(p, 7, 7, .7), .52, .72, 0, .55), n.remap(z, .0, .55, .9, .25))
    n.surface(n.shader(Base_Color=n.mix(lime, col, (.62, .50, .42)), Roughness=.86, Specular_IOR_Level=.25, Normal=n.bump(q, .22, .006, n.bump(n.noise(p, 90, 4, .6), .25, .004))))
    prof = K.smooth_profile([(0, 0), (.245, 0), (.268, .012), (.282, .05), (.345, .44), (.350, .455)], 5) + [(.392, .458), (.402, .470), (.412, .60), (.408, .622), (.394, .630), (.372, .628), (.362, .615), (.352, .50), (.335, .46), (0, .45)]
    K.lathe(prof, m=n.m, seg=160)
    K.lathe(K.smooth_profile([(0, .0), (.36, 0), (.40, .02), (.425, .075), (.415, .082), (.395, .05), (.36, .03), (0, .03)], 4), (0, 0, -.028), n.m, 160)
    # soil: a rough mound with crumbs and small stones
    g = np.random.default_rng(3); R, A = np.meshgrid(np.linspace(0, .356, 70), TAU * np.arange(220) / 220, indexing="ij")
    X, Y = R * np.cos(A), R * np.sin(A); Z = np.array([.578 - .16 * r * r + .020 * mnoise.fractal(Vector((x * 13, y * 13, 1)), .8, 2.1, 6) for x, y, r in zip(X.ravel(), Y.ravel(), R.ravel())])
    s = Net("soil"); sp = s.coord("Object"); sf = s.noise(sp, 38, 7, .7); s.surface(s.shader(Base_Color=s.ramp(sf, [(.3, (.016, .010, .007)), (.6, (.045, .028, .018)), (.8, (.10, .068, .045))]), Roughness=1, Specular_IOR_Level=.15, Normal=s.bump(sf, 1, .012)))
    fast(np.stack([X.ravel(), Y.ravel(), Z], -1), grid_faces(70, 220, True), s.m, True, name="soil")
    bm = ball_mesh(np.array([[0, 0, 0, 1.]]), 2); V, F, k = [], [], 0
    for _ in range(420):
        r, a = .345 * math.sqrt(g.random()), g.uniform(0, TAU); c = g.uniform(.004, .013); q_ = bm[0] * g.uniform(.6, 1.25, 3) * c * (1 + .18 * g.normal(size=(len(bm[0]), 1)))
        V.append(q_ + np.array([r * math.cos(a), r * math.sin(a), .580 - .16 * r * r + c * .3])); F.append(bm[1] + k); k += len(q_)
    fast(np.concatenate(V), np.concatenate(F), s.m, True, name="crumbs")
    # stem and leaves, turning by the golden angle; big at the bottom, small and light at the top
    st = Net("stem"); sq = st.coord("Object"); st.surface(st.shader(Base_Color=st.mix(st.remap(st.sep(sq)[2], .55, 1.35, 0, 1), (.13, .115, .045), (.13, .24, .045)), Roughness=.5, Subsurface_Weight=.1, Normal=st.bump(st.noise(st.vmath("MULTIPLY", sq, (60, 60, 8)), 1, 4, .6), .2, .004)))
    W = Wood(); t = np.linspace(0, 1, 40); H = 1.02; path = lambda q: np.stack([.045 * np.sin(q * 4.2), .03 * np.sin(q * 3 + 1) - .025, .56 + H * q], -1)     # noqa: E731
    W.limb(path(t), .019 * (1 - .62 * t) * (1 + .35 * np.exp(-t / .03)), 16); m = broad_leaf_mat()
    n_ = 15
    for i in range(n_):
        f_ = i / (n_ - 1); q0 = .20 + .80 * f_ ** .9; base = path(np.array([q0]))[0]; a = 2.39996 * i + .5; el = -.08 + 1.05 * f_ ** 1.6 + g.uniform(-.1, .1)
        L = (.52 - .36 * f_ ** 1.5) * g.uniform(.92, 1.08); pl = .20 * (1 - .72 * f_); d = np.array([math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el)])
        tt = np.linspace(0, 1, 9)[:, None]; P = base + d * pl * tt + np.array([0, 0, .045 * (1 - f_)]) * (tt * (2 - tt)); W.limb(P, np.linspace(.0085, .0052, 9) * (1 - .4 * f_), 8)
        V, F, uv = leaf_shape(L, L * .335, .30 + .25 * f_, .62 - .30 * f_, .018, i)
        o = fast(V, F, m, True, name="leaf", uv=uv, attr={"tone": np.full(len(V), .18 + .80 * f_ ** 1.3)})
        dd = P[-1] - P[-3]; dd /= np.linalg.norm(dd); x = np.cross(dd, [0, 0, 1.]); x /= np.linalg.norm(x); zz = np.cross(x, dd)
        o.matrix_basis = Matrix.Translation(P[-1] - dd * .006) @ Matrix([[x[j], dd[j], zz[j]] for j in range(3)]).to_4x4() @ Matrix.Rotation(g.uniform(-.22, .22), 4, "Y"); K.subsurf(o, 1)
    W.mesh(st.m, name="stems")


# ================================================================== land blocks
def block(h, wx, wy, m_top, m_side, base=-.02, name="land", attr=None):
    """Piece of landscape cut out of the ground: height map on top, four cut sides."""
    ny, nx = h.shape; X, Y = np.meshgrid(np.linspace(-wx, wx, nx), np.linspace(-wy, wy, ny))
    top = fast(np.stack([X, Y, h], -1).reshape(-1, 3), grid_faces(ny, nx), m_top, True, name=name, attr=attr)
    for ex, ey, ez in ((X[0], Y[0], h[0]), (X[-1][::-1], Y[-1][::-1], h[-1][::-1]), (X[:, 0][::-1], Y[:, 0][::-1], h[:, 0][::-1]), (X[:, -1], Y[:, -1], h[:, -1])):
        n = len(ex); k = np.linspace(0, 1, 8)[:, None]
        V = np.stack([np.repeat(ex[None], 8, 0), np.repeat(ey[None], 8, 0), base + (ez[None] - base) * k], -1)
        fast(V.reshape(-1, 3), grid_faces(8, n), m_side, True, name="side")
    return top


def strata_mat(name, stops, wob=.05, scale=1.0):
    """Cut earth: layers of rock and soil with stones and cracks."""
    n = Net(name); p = n.coord("Object"); z = n.sep(p)[2]
    big = n.noise(p, 2.2, 5, .6); f = n.noise(n.vmath("MULTIPLY", p, (3, 3, 26)), 1, 6, .62); g = n.noise(p, 34, 6, .68)
    t = n.math("ADD", z, n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", big, .5), wob * 2), n.math("MULTIPLY", n.math("SUBTRACT", f, .5), wob)))
    c = n.ramp(n.remap(t, 0, .40, 0, 1), stops); c = n.mix(1, c, n.remap(f, .3, .7, .62, 1.25), "MULTIPLY"); c = n.mix(1, c, n.remap(g, .3, .7, .70, 1.2), "MULTIPLY")
    v = n.voronoi(n.vmath("MULTIPLY", p, (1, 1, 1.7)), 15 * scale); st = n.remap(v, .16, .24, 1, 0, True); st = n.math("MULTIPLY", st, n.remap(n.noise(p, 3, 2), .48, .58, 0, 1)); c = n.mix(n.math("MULTIPLY", st, .6), c, (.30, .27, .23))
    return n.surface(n.shader(Base_Color=c, Roughness=.95, Specular_IOR_Level=.2, Normal=n.bump(n.math("ADD", n.math("ADD", f, n.math("MULTIPLY", g, .7)), st), .8, .020)))


def firs(pts, m, size=(.020, .042), seed=1):
    """Thousands of small fir trees (ragged cones)."""
    g = np.random.default_rng(seed); n = len(pts); k = 7; a = TAU * np.arange(k) / k; V = []; F = []; c = 0
    for z0, z1, r in ((.10, .55, .24), (.34, .78, .18), (.58, 1.0, .115)):
        V += [(r * (1 + .16 * (-1) ** i) * math.cos(q), r * (1 + .16 * (-1) ** i) * math.sin(q), z0 - .05 * (i % 2)) for i, q in enumerate(a)] + [(0, 0, z1)]
        F += [(c + i, c + (i + 1) % k, c + k) for i in range(k)]; c += k + 1
    V = np.array(V); F = np.array(F); s = g.uniform(*size, n); t = g.uniform(0, TAU, n); x = V[None, :, 0] * np.cos(t)[:, None] - V[None, :, 1] * np.sin(t)[:, None]; y = V[None, :, 0] * np.sin(t)[:, None] + V[None, :, 1] * np.cos(t)[:, None]
    W = np.stack([x, y, np.repeat(V[None, :, 2], n, 0)], -1) * s[:, None, None] + pts[:, None]
    return fast(W.reshape(-1, 3), (F[None] + (np.arange(n) * len(V))[:, None, None]).reshape(-1, 3), m, False, name="firs", attr={"tone": np.repeat(g.uniform(0, 1, n), len(V))})


def slopes(h, wx, wy):
    gy, gx = np.gradient(h, 2 * wy / (h.shape[0] - 1), 2 * wx / (h.shape[1] - 1)); return np.hypot(gx, gy)


@prop("mountain", swing=20, yaw=-24, tags="snowy mountain, piece of landscape with forest", cam=dict(height=2.9, look=(0, 0, .5)), fit=.97, samples=44)
def mountain():
    relight(.18, .5, .25, .35, .42); sun_lamp((-1.0, -.42, .62), 5.6, .6, (1, .92, .80))
    h = np.load(TEX + "mountain.npy").astype(np.float64); wx, wy = 1.2, 1.0; h = .26 + (h - .03) * 1.08; ny, nx = h.shape
    sl = slopes(h, wx, wy)
    n = Net("alps"); p = n.coord("Object"); z = n.sep(p)[2]; nz = n.sep(n.node("NewGeometry").outputs["Normal"])[2]
    f1, f2, f3 = n.noise(p, 5, 7, .62), n.noise(p, 30, 7, .68), n.noise(n.vmath("MULTIPLY", p, (4, 4, 24)), 1.2, 6, .62, dist=.4)
    rock = n.ramp(n.math("ADD", n.math("MULTIPLY", f3, .6), n.math("MULTIPLY", f2, .4)), [(.32, (.055, .050, .048)), (.50, (.150, .135, .120)), (.68, (.29, .265, .235))])
    green = n.ramp(n.math("ADD", n.math("MULTIPLY", f1, .5), n.math("MULTIPLY", f2, .5)), [(.35, (.030, .050, .014)), (.55, (.075, .100, .028)), (.70, (.150, .140, .062))])
    hz = n.math("ADD", z, n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", f1, .5), .34), n.math("MULTIPLY", n.math("SUBTRACT", f2, .5), .10)))
    gr = n.math("MULTIPLY", n.remap(hz, .46, .66, 1, 0, True), n.remap(nz, .52, .74, 0, 1, True)); col = n.mix(gr, rock, green)
    sn = n.math("MULTIPLY", n.remap(hz, .60, .76, 0, 1, True), n.remap(n.math("ADD", nz, n.math("MULTIPLY", n.math("SUBTRACT", f2, .5), .35)), n.remap(z, .6, 1.25, .66, .40), n.remap(z, .6, 1.25, .76, .52), 0, 1, True))
    col = n.mix(sn, col, (.86, .90, .96)); bh = n.math("ADD", n.math("MULTIPLY", f2, .7), n.math("MULTIPLY", f3, .8))
    b = n.node("Bump"); n.set(b.inputs["Strength"], n.remap(sn, 0, 1, .9, .16)); b.inputs["Distance"].default_value = .022; n.set(b.inputs["Height"], bh)
    n.surface(n.shader(Base_Color=col, Roughness=n.remap(sn, 0, 1, .95, .55), Specular_IOR_Level=.25, Subsurface_Weight=n.math("MULTIPLY", sn, .0), Normal=b.outputs[0]))
    side = strata_mat("cutrock", [(0, (.105, .090, .080)), (.35, (.190, .155, .125)), (.55, (.125, .100, .080)), (.80, (.150, .095, .055)), (.95, (.060, .038, .022)), (1, (.040, .050, .018))])
    block(h, wx, wy, n.m, side)
    g = np.random.default_rng(6); q = g.integers(4, [ny - 4, nx - 4], (60000, 2)); H, S = h[q[:, 0], q[:, 1]], sl[q[:, 0], q[:, 1]]
    pat = np.array([mnoise.fractal(Vector((a / 60, b / 60, 3)), .9, 2, 4) for a, b in q]); keep = (S < 1.15) & (H + g.normal(0, .035, len(q)) < .60 + .10 * pat) & (pat + g.normal(0, .18, len(q)) > -.05); q = q[keep][:9000]
    pts = np.stack([-wx + 2 * wx * q[:, 1] / (nx - 1), -wy + 2 * wy * q[:, 0] / (ny - 1), h[q[:, 0], q[:, 1]] - .003], -1)
    firs(pts, leaf_mat("fir", [(0, (.008, .022, .010)), (.6, (.016, .040, .014)), (1, (.038, .068, .020))], .12, .7))


@prop("volcano", loop=True, frames=120, swing=5, yaw=-12, tags="erupting volcano, lava streams, ash cloud", cam=dict(height=2.6, look=(0, 0, .8)), fit=.95, samples=44)
def volcano():
    relight(.12, .45, .35, .45, .34); sun_lamp((-1.0, -.40, .70), 3.6, .8, (1, .90, .78)); fog_render(5)
    d = np.load(TEX + "volcano.npy").astype(np.float64); wx, wy = 1.15, 1.0; h = .16 + d[0] * 1.10; lava = np.clip(d[1], 0, 1); cr = float(h[270:290, 270:290].min()); peak = float(h.max())
    n = Net("ashland"); ck = n.value(); p = n.coord("Object"); z = n.sep(p)[2]; nz = n.sep(n.node("NewGeometry").outputs["Normal"])[2]; a = n.node("Attribute"); a.attribute_name = "lava"
    f1, f2, f3 = n.noise(p, 4, 7, .62), n.noise(p, 32, 7, .68), n.noise(n.vmath("MULTIPLY", p, (5, 5, 22)), 1.2, 6, .62, dist=.4)
    rock = n.ramp(n.math("ADD", n.math("MULTIPLY", f3, .55), n.math("MULTIPLY", f2, .45)), [(.32, (.026, .022, .021)), (.50, (.070, .058, .052)), (.68, (.155, .120, .098))])
    red = n.remap(n.math("ADD", z, n.math("MULTIPLY", f1, .3)), .95, 1.15, 0, .55, True); rock = n.mix(red, rock, (.17, .070, .042))
    hz = n.math("ADD", z, n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", f1, .5), .36), n.math("MULTIPLY", n.math("SUBTRACT", f2, .5), .12)))
    gr = n.math("MULTIPLY", n.remap(hz, .30, .46, 1, 0, True), n.remap(nz, .55, .8, 0, 1, True)); col = n.mix(gr, rock, n.ramp(f2, [(.35, (.024, .042, .012)), (.6, (.060, .085, .024)), (.72, (.12, .11, .045))]))
    flow = n.vmath("ADD", p, n.vmath("SCALE", p, scale=0.0)); crust = boil(n, flow, ck.outputs[0], 24, 6, .66, .9, 1.2)
    lv = a.outputs["Fac"]; hot = n.math("SUBTRACT", n.math("MULTIPLY", lv, 1.45), n.math("MULTIPLY", n.remap(crust, .35, .65, 0, 1), .85)); hot = n.remap(hot, .05, .95, 0, 1)
    scorch = n.remap(lv, .02, .35, 0, 1, True); col = n.mix(scorch, col, (.014, .011, .010))
    em = n.ramp(hot, [(0, (0, 0, 0)), (.18, (.22, .006, .0005)), (.45, (1, .075, .004)), (.75, (1, .17, .010)), (1, (1, .42, .05))])
    n.surface(n.shader(Base_Color=col, Roughness=.9, Specular_IOR_Level=.25, Emission_Color=em, Emission_Strength=n.remap(hot, 0, 1, 0, 2.7), Normal=n.bump(n.math("ADD", n.math("ADD", n.math("MULTIPLY", f2, .8), f3), n.math("MULTIPLY", crust, .5)), .9, .020)))
    block(h, wx, wy, n.m, strata_mat("cutash", [(0, (.070, .058, .052)), (.30, (.140, .100, .078)), (.42, (.050, .044, .042)), (.62, (.170, .125, .095)), (.72, (.060, .050, .046)), (.92, (.045, .030, .020)), (1, (.035, .040, .015))]), attr={"lava": lava})
    # ash: balls that rise from the crater, swell and drift; each one takes over the place of the next, so it never ends
    g = np.random.default_rng(8); N, kids = 34, 26; ph = np.arange(N) / N; off = g.normal(size=(N, kids, 3)); off /= np.linalg.norm(off, axis=2)[..., None]; kr = g.uniform(.30, .56, (N, kids)); kr[:, 0] = 1; off[:, 0] = 0
    side = g.uniform(-1, 1, (N, 2)); bv, bf = ball_mesh(np.array([[0, 0, 0, 1.]]), 2); M = N * kids; F = (bf[None] + (np.arange(M) * len(bv))[:, None, None]).reshape(-1, 3)
    src = fast(np.zeros((M * len(bv), 3)), F, None, True, name="ash_src"); src.hide_render = True
    fm = Net("ash"); at = fm.node("Attribute"); at.attribute_name = "density"; fp = fm.coord("Object"); fz = fm.sep(fp)[2]; w = fm.noise(fp, 8, 5, .62); den = at.outputs["Fac"]
    q = fm.remap(fm.math("SUBTRACT", den, fm.math("MULTIPLY", fm.math("SUBTRACT", 1.0, den), fm.math("MULTIPLY", w, .6))), 0, .55, 0, 1, True)
    vp = fm.node("VolumePrincipled"); vp.inputs["Density Attribute"].default_value = ""; fm.set(vp.inputs["Density"], fm.math("MULTIPLY", q, fm.remap(fz, 1.45, 2.35, 75, 34))); vp.inputs["Anisotropy"].default_value = .3
    fm.set(vp.inputs["Color"], fm.ramp(fm.remap(fz, .9, 2.4, 0, 1), [(0, (.36, .30, .27)), (.4, (.50, .465, .445)), (1, (.70, .68, .67))]))
    vp.inputs["Emission Color"].default_value = (1, .17, .02, 1); fm.set(vp.inputs["Emission Strength"], fm.math("MULTIPLY", q, fm.remap(fz, cr + .05, cr + .42, 26, 0, True))); fm.volume(vp.outputs[0])
    vol = D.volumes.new("ash"); vo = D.objects.new("ash", vol); K.link(vo); md = vo.modifiers.new("m2v", "MESH_TO_VOLUME"); md.object = src; md.resolution_mode = "VOXEL_SIZE"; md.voxel_size = .017; md.density = 1; md.interior_band_width = .045
    for sc, st in ((.15, .08), (.05, .035)):
        t = D.textures.new("ac", "CLOUDS"); t.noise_scale = sc; t.noise_depth = 3; dp = vo.modifiers.new("d", "VOLUME_DISPLACE"); dp.texture = t; dp.strength = st; dp.texture_map_mode = "LOCAL"; dp.texture_mid_level = (.5,) * 3
    vol.materials.append(fm.m)
    # glowing stones and drops of lava thrown out of the crater
    J = 300; js = g.uniform(0, 1, J); jt = g.uniform(.12, .26, J); ja = g.uniform(0, TAU, J); jv = g.uniform(.10, .75, J) ** 1.2; jz = g.uniform(1.5, 3.3, J); jr = g.uniform(.0035, .0105, J); ib, if_ = ball_mesh(np.array([[0, 0, 0, 1.]]), 1)
    fe = Net("embers"); fe.surface(fe.emit(fe.ramp(fe.noise(fe.coord("Object"), 9, 2), [(.35, (1, .10, .006)), (.65, (1, .34, .04))]), 11))
    emb = fast(np.zeros((J * len(ib), 3)), (if_[None] + (np.arange(J) * len(ib))[:, None, None]).reshape(-1, 3), fe.m, True, name="embers"); emb.visible_shadow = False
    lamp = K.point((0, -.02, cr + .16), 14, (1, .32, .06), .07); lamp2 = K.point((0, -.25, peak + .15), 5, (1, .32, .06), .08)
    frame(1.12, 1.19, (0, 0, 1.19), ("land", "side"))

    def anim(u):
        t = (ph + 2 * u / 1.0 * (1 / 2)) % 1.0
        e = t ** .80; rad = (.055 + .30 * e ** 1.05) * np.minimum(1, t * 9) * np.clip((1 - t) / .16, 0, 1) ** .5; z0 = cr + .05 + 1.62 * e * (1 - .12 * e)
        c = np.stack([side[:, 0] * (.02 + .24 * e) + .26 * e ** 2.2, side[:, 1] * (.02 + .20 * e) + .05 * e, z0], -1)
        ang = 1.6 * t[:, None] * np.sign(side[:, :1]) ; ox = off[..., 0] * np.cos(ang) - off[..., 2] * np.sin(ang); oz = off[..., 0] * np.sin(ang) + off[..., 2] * np.cos(ang)
        cc = c[:, None] + np.stack([ox, off[..., 1], oz], -1) * rad[:, None, None] * .86; rr = rad[:, None] * kr * .92 + 1e-5
        src.data.vertices.foreach_set("co", (cc[:, :, None] + bv * rr[..., None, None]).astype(np.float32).ravel()); src.data.update()
        q = (u * 2 + js) % 1.0; s = q / jt; on = (s < 1); tt = np.minimum(s, 1) * jt * 1.6 / 1.0; vz = jz; x = jv * tt * np.cos(ja); y = jv * tt * np.sin(ja); zz = cr + .02 + vz * tt - 5.2 * tt * tt
        r = jr * on * (1 - .5 * np.minimum(s, 1)); v = np.stack([jv * np.cos(ja), jv * np.sin(ja), vz - 10.4 * tt], -1); L = np.linalg.norm(v, axis=1); v /= L[:, None]
        w_ = ib[None] * r[:, None, None]; st = (w_ * v[:, None]).sum(-1, keepdims=True); w_ = w_ + v[:, None] * st * (1.6 * L[:, None, None])
        emb.data.vertices.foreach_set("co", (np.stack([x, y, zz], -1)[:, None] + w_).astype(np.float32).ravel()); emb.data.update()
        fl = 1 + .18 * math.sin(TAU * 5 * u) + .12 * math.sin(TAU * 11 * u + 1); lamp.data.energy = 14 * fl; lamp2.data.energy = 4 * fl; ck.outputs[0].default_value = u % 1.0
    return anim


# ================================================================== the sea
def seabed_mat():
    """Cut sea floor: sand, a bed of gravel, clay and dark broken rock underneath."""
    n = Net("cutsand"); p = n.coord("Object"); z = n.sep(p)[2]; big = n.noise(p, 2.4, 6, .62); mid = n.noise(p, 11, 6, .66); fine = n.noise(p, 70, 5, .7)
    t = n.math("ADD", z, n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", big, .5), .16), n.math("MULTIPLY", n.math("SUBTRACT", mid, .5), .05)))
    c = n.ramp(n.remap(t, -.26, .20, 0, 1), [(0, (.040, .038, .042)), (.30, (.075, .068, .066)), (.36, (.13, .080, .052)), (.52, (.19, .118, .070)), (.57, (.25, .195, .14)), (.72, (.32, .25, .175)), (.78, (.50, .40, .27)), (1, (.60, .50, .355))])
    c = n.mix(1, c, n.remap(mid, .3, .7, .66, 1.25), "MULTIPLY"); c = n.mix(1, c, n.remap(fine, .3, .7, .72, 1.22), "MULTIPLY")
    v = n.node("TexVoronoi", feature="F1"); n.set(v.inputs["Vector"], n.vmath("ADD", n.vmath("MULTIPLY", p, (1, 1, 1.5)), n.vmath("SCALE", n.comb(mid, big, mid), scale=.06))); v.inputs["Scale"].default_value = 17
    zone = n.math("MULTIPLY", n.remap(t, -.03, .01, 0, 1, True), n.remap(t, .075, .11, 1, 0, True)); st = n.math("MULTIPLY", n.remap(v.outputs["Distance"], .30, .44, 1, 0, True), zone)      # the gravel
    tone = n.sep(v.outputs["Color"])[0]; c = n.mix(st, c, n.ramp(tone, [(0, (.10, .095, .09)), (.4, (.27, .24, .20)), (.7, (.42, .37, .30)), (1, (.17, .11, .08))]))
    cr = n.node("TexVoronoi", feature="DISTANCE_TO_EDGE"); n.set(cr.inputs["Vector"], n.vmath("ADD", n.vmath("MULTIPLY", p, (1, 1, 1.6)), n.vmath("SCALE", n.comb(mid, big, mid), scale=.22))); cr.inputs["Scale"].default_value = 5.5
    deep = n.remap(t, -.115, -.085, 1, 0, True); crack = n.math("MULTIPLY", n.remap(cr.outputs[0], .0, .045, 1, 0, True), deep); c = n.mix(n.math("MULTIPLY", crack, .8), c, (.012, .011, .012))
    h = n.math("ADD", n.math("ADD", n.math("MULTIPLY", mid, .8), n.math("MULTIPLY", fine, .35)), n.math("SUBTRACT", n.math("MULTIPLY", st, .9), n.math("MULTIPLY", crack, .9)))
    return n.surface(n.shader(Base_Color=c, Roughness=.95, Specular_IOR_Level=.2, Normal=n.bump(h, .9, .022)))


@prop("ocean", loop=True, frames=120, yaw=-28, swing=4, tags="block cut out of the sea: waves on top, sunlight in the water, fish, sand floor", cam=dict(height=2.7, look=(0, 0, .6)), fit=.95, samples=64)
def ocean():
    relight(.25, .5, .35, .6, .40); sun_lamp((-.42, -.35, 1.0), 9.0, .4, (1, .95, .86)); c = bpy.context.scene.cycles; c.volume_bounces = 0; c.transparent_max_bounces = 20
    for q in ("rimL", "rimR", "fill", "key"):
        D.objects[q].visible_glossy = False
    N, S, Z = 280, 1.0, 1.02; X, Y = np.meshgrid(np.linspace(-S, S, N), np.linspace(-S, S, N)); g = np.random.default_rng(4); W = []
    for k in range(34):                                                          # waves: long ones slow, short ones quick, all whole turns per clip
        f = 1.7 * 1.13 ** k * g.uniform(.92, 1.08); a = -.45 + g.normal(0, .60); W.append((f * math.cos(a), f * math.sin(a), max(1, round(1.15 * math.sqrt(f))), g.uniform(0, TAU), .0255 * (1.7 / f) ** 1.13))
    n = Net("sea"); ck = n.value(); clock = ck.outputs[0]; p = n.coord("Object"); lp = n.node("LightPath"); ge = n.node("NewGeometry"); px, py, pz = n.sep(p)
    ripple = n.math("ADD", boil(n, p, clock, 17, 4, .6, 1.6), n.math("MULTIPLY", boil(n, p, clock, 48, 3, .6, 2.4), .35))
    top = n.node("BsdfGlass"); top.inputs["IOR"].default_value = 1.33; top.inputs["Roughness"].default_value = .0; n.set(top.inputs["Color"], (.86, .96, 1.0)); n.set(top.inputs["Normal"], n.bump(ripple, .30, .012))
    # sunlight is gathered by the waves into a moving net of bright lines: that is what the shadow rays see
    flat = n.vmath("ADD", n.vmath("MULTIPLY", p, (1, 1, 0)), n.vmath("SCALE", n.comb(n.noise(p, 3), n.noise(p, 3.4), 0), scale=.3))
    ca, cb = (n.voronoi(flat, 5.0, "F1", n.math("ADD", clock, o_), "Distance") for o_ in (0.0, -1.0))
    net = n.math("ADD", n.math("MULTIPLY", ca, n.math("SUBTRACT", 1, clock)), n.math("MULTIPLY", cb, clock)); net = n.math("POWER", n.remap(net, .12, .62, 0, 1), 2.2)
    tr = n.node("BsdfTransparent"); n.set(tr.inputs[0], n.mix(n.math("MULTIPLY", net, 1.0, clamp=True), (.30, .36, .38), (1, 1, 1)))
    fo = n.node("Attribute"); fo.attribute_name = "foam"; fn = n.noise(p, 30, 7, .72)
    ff = n.math("MULTIPLY", n.remap(n.math("ADD", fo.outputs["Fac"], n.math("MULTIPLY", n.math("SUBTRACT", fn, .5), 1.9)), .55, 1.0, 0, 1, True), .92)
    foam = n.shader(Base_Color=(.86, .90, .92), Roughness=.9, Specular_IOR_Level=.2, Normal=n.bump(fn, .4, .01))
    sheet = n.blend(ff, top.outputs[0], foam)
    # the cut faces: clear like the glass of an aquarium; behind them the far side fades into the blue of deep water
    haze = n.noise(n.vmath("MULTIPLY", p, (1.3, 1.3, .8)), 1.6, 4, .55); hz = n.math("ADD", pz, n.math("MULTIPLY", n.math("SUBTRACT", haze, .5), .22))
    deep = n.emit(n.ramp(n.remap(hz, .12, 1.0, 0, 1), [(0, (.004, .050, .092)), (.45, (.008, .115, .185)), (.85, (.030, .27, .36)), (1, (.10, .46, .54))]), 1.0)
    gl = n.node("BsdfGlossy"); gl.inputs["Roughness"].default_value = .10; cut = n.blend(.035, n.clear(), gl.outputs[0])
    far = n.math("MAXIMUM", n.math("GREATER_THAN", py, S - .012), n.math("LESS_THAN", px, -S + .012)); cut = n.blend(far, cut, deep)
    side_ = n.math("LESS_THAN", n.math("ABSOLUTE", n.sep(ge.outputs["True Normal"])[2]), .05)
    n.nt.links.new(n.blend(lp.outputs["Is Shadow Ray"], n.blend(side_, sheet, cut), n.blend(side_, tr.outputs[0], n.clear())), n.out.inputs["Surface"])
    ab = n.node("VolumeAbsorption"); ab.inputs[0].default_value = (.03, .56, .76, 1); ab.inputs[1].default_value = .95
    ve = n.node("Emission"); ve.inputs[0].default_value = (.02, .30, .42, 1); ve.inputs[1].default_value = .13
    ad = n.node("AddShader"); n.set(ad.inputs[0], ab.outputs[0]); n.set(ad.inputs[1], ve.outputs[0]); n.volume(ad.outputs[0])
    top_i = np.arange(N * N).reshape(N, N); per = np.concatenate([top_i[0], top_i[1:, -1], top_i[-1, :-1][::-1], top_i[1:-1, 0][::-1]]); m_ = len(per); K_ = 6; F = [grid_faces(N, N)]; V0 = np.zeros((N * N + m_ * K_, 3), np.float32)
    idx = np.concatenate([per[None], N * N + np.arange(m_ * K_).reshape(K_, m_)]); idx = np.concatenate([idx, idx[:, :1]], 1); F.append(np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4))
    bot = len(V0); V0 = np.concatenate([V0, [[0, 0, .02]]]); ring = idx[-1]
    F.append(np.stack([ring[:-1:2][:m_ // 2], np.full(m_ // 2, bot), ring[2::2][:m_ // 2], ring[1::2][:m_ // 2]], -1))
    sea = fast(V0, np.concatenate(F), n.m, True, name="sea", attr={"foam": np.zeros(len(V0))}); me = sea.data; me.set_sharp_from_angle(angle=math.radians(50))
    # beams of sunlight: faint curtains that hang from the surface along the direction of the sun
    b = Net("beams"); bp = b.coord("Object"); bck = b.value(); bx, by, bz = b.sep(bp); run = b.math("SUBTRACT", bx, b.math("MULTIPLY", bz, -.34))
    q1 = boil(b, b.comb(b.math("MULTIPLY", run, 5.5), by, 0), bck.outputs[0], 1.0, 4, .62, 1.1); q2 = boil(b, b.comb(b.math("MULTIPLY", run, 1.7), by, 4), bck.outputs[0], 1.0, 2, .5, .5)
    ba = b.math("MULTIPLY", b.math("MULTIPLY", b.math("POWER", b.remap(q1, .44, .74, 0, 1), 1.4), b.remap(q2, .36, .62, .1, 1, True)), b.math("POWER", b.remap(bz, .22, .98, 0, 1), 1.3)); ba = b.math("MULTIPLY", ba, b.math("MULTIPLY", b.remap(bz, .90, .985, 1, 0, True), b.remap(b.math("ABSOLUTE", bx), .80, .985, 1, 0, True)))
    ads = b.node("AddShader"); b.set(ads.inputs[0], b.clear()); b.set(ads.inputs[1], b.emit((.42, .92, 1.0), b.math("MULTIPLY", ba, .34))); b.surface(ads.outputs[0])
    for y_ in (-.62, -.20, .22, .66):
        o = K.mesh_obj("beam", [(-.985, y_, .18), (.985, y_, .18), (.985, y_, .985), (-.985, y_, .985)], [(0, 1, 2, 3)], b.m, 0); o.visible_shadow = o.visible_diffuse = o.visible_glossy = False
    # sand floor with ripples, stones and sea grass
    floor = lambda x, y: .15 + .07 * mnoise.fractal(Vector((x * 1.4, y * 1.4, 4)), 1, 2, 5) + .006 * math.sin(38 * (x * .8 + y * .4) + 4 * math.sin(3 * y))                        # noqa: E731
    sx = np.linspace(-S - .004, S + .004, 200); SX, SY = np.meshgrid(sx, sx); sh = np.array([floor(x, y) for x, y in zip(SX.ravel(), SY.ravel())]).reshape(200, 200)
    s = Net("sand"); q = s.coord("Object"); sf = s.noise(q, 60, 6, .7); s.surface(s.shader(Base_Color=s.ramp(s.noise(q, 4, 6, .65), [(.35, (.46, .37, .24)), (.65, (.68, .57, .40))]), Roughness=.95, Specular_IOR_Level=.2, Normal=s.bump(sf, .6, .010)))
    fast(np.stack([SX, SY, sh], -1).reshape(-1, 3), grid_faces(200, 200), s.m, True, name="sand"); side = seabed_mat(); low = -.25
    for ex, ey, ez, ax, ay in ((SX[0], SY[0], sh[0], 0, -1), (SX[-1][::-1], SY[-1][::-1], sh[-1][::-1], 0, 1), (SX[:, 0][::-1], SY[:, 0][::-1], sh[:, 0][::-1], -1, 0), (SX[:, -1], SY[:, -1], sh[:, -1], 1, 0)):
        t = np.linspace(0, 1, 40)[:, None]; zz = low + (ez - low) * t; rough = np.array([mnoise.fractal(Vector((x * 5, y * 5, z_ * 6)), .9, 2, 5) for x, y, z_ in zip(np.repeat(ex[None], 40, 0).ravel(), np.repeat(ey[None], 40, 0).ravel(), zz.ravel())]).reshape(40, 200)
        k_ = np.clip((1 - t) * 6, 0, 1) * np.clip(np.minimum(np.arange(200), 199 - np.arange(200)) / 14, 0, 1)[None]; out = rough * .020 * k_ - .010 * k_
        fast(np.stack([ex[None] + ax * out, ey[None] + ay * out, zz], -1).reshape(-1, 3), grid_faces(40, 200), side, True, name="sandside")
    K.mesh_obj("under", [(-S, -S, low + .004), (S, -S, low + .004), (S, S, low + .004), (-S, S, low + .004)], [(0, 1, 2, 3)], side, 0)
    st = Net("stone"); q = st.coord("Object"); f = st.noise(q, 9, 7, .66); st.surface(st.shader(Base_Color=st.ramp(f, [(.35, (.075, .078, .066)), (.55, (.19, .175, .14)), (.70, (.30, .19, .13))]), Roughness=.9, Normal=st.bump(f, 1, .03)))
    for k in range(17):
        x, y = g.uniform(-.80, .80, 2); r = g.uniform(.035, .12); o = K.ico(r, (x, y, floor(x, y) + r * .22), st.m, 4); o.scale = (1, g.uniform(.7, 1.2), g.uniform(.55, .85)); o.rotation_euler = (0, 0, g.uniform(0, 6)); K.displace(o, r * .7, r * 1.1)
    gm = Net("weed"); q = gm.sep(gm.coord("Object"))[2]; gc = gm.ramp(gm.remap(q, .12, .50, 0, 1), [(0, (.020, .050, .012)), (.6, (.070, .150, .030)), (1, (.190, .270, .060))]); tl = gm.node("BsdfTranslucent"); gm.set(tl.inputs[0], gc)
    gm.surface(gm.blend(.35, gm.shader(Base_Color=gc, Roughness=.5), tl.outputs[0])); B0, BH, BP, BW = [], [], [], []
    for tx, ty in ((-.62, -.72), (-.50, -.66), (.70, -.52), (.62, -.30), (.05, -.80), (-.15, .25), (.74, .45), (-.70, .1)):
        for _ in range(16):
            x, y = tx + g.normal(0, .035), ty + g.normal(0, .035); B0.append((x, y, floor(x, y) - .01)); BH.append(g.uniform(.12, .34)); BP.append(g.uniform(0, TAU)); BW.append(g.uniform(.005, .009))
    B0, BH, BP, BW = np.array(B0), np.array(BH), np.array(BP), np.array(BW); nb = len(B0); lv = np.linspace(0, 1, 9)
    weed = fast(np.zeros((nb * 18, 3)), (grid_faces(9, 2)[None] + (np.arange(nb) * 18)[:, None, None]).reshape(-1, 4), gm.m, True, name="weed")
    # a small school of silver fish that swims round
    fm = Net("fish"); q = fm.sep(fm.coord("Object")); mark = fm.noise(fm.coord("Object"), 16, 3, .6); hgt = fm.math("ADD", q[2], fm.math("MULTIPLY", fm.math("SUBTRACT", mark, .5), .06))
    fc = fm.ramp(fm.remap(hgt, -.15, .15, 0, 1), [(0, (.88, .88, .84)), (.42, (.74, .78, .80)), (.60, (.46, .56, .62)), (.74, (.080, .170, .260)), (1, (.030, .075, .130))]); fc = fm.mix(fm.math("MULTIPLY", fm.remap(q[0], -.36, -.46, 0, 1, True), .9), fc, (.92, .62, .10))
    sc_ = fm.voronoi(fm.vmath("MULTIPLY", fm.coord("Object"), (1, .4, 1)), 34); fm.surface(fm.shader(Base_Color=fc, Metallic=.18, Roughness=.34, Specular_IOR_Level=.6, Emission_Color=fc, Emission_Strength=.16, Normal=fm.bump(sc_, .25, .008)))
    eye = K.mat("fisheye", (.012, .012, .014), 0, .08); fishes = []; prof = [(-.5, .004, .012), (-.42, .034, .012), (-.2, .115, .045), (.05, .165, .066), (.24, .140, .062), (.38, .085, .044), (.47, .030, .020), (.5, .006, .006)]
    ps = np.array(K.smooth_profile(prof, 5)); k = 18; a = TAU * np.arange(k) / k; FV = np.stack([np.repeat(ps[:, :1], k, 1), ps[:, 2:3] * np.sin(a), ps[:, 1:2] * np.cos(a)], -1).reshape(-1, 3)
    fins = [(-.44, 0, .025), (-.60, .004, .115), (-.74, .006, .19), (-.645, 0, 0), (-.74, .006, -.19), (-.60, .004, -.115), (-.44, 0, -.025), (.14, 0, .150), (.00, 0, .245), (-.16, 0, .150), (-.27, 0, .085), (.02, 0, -.155), (-.08, 0, -.225), (-.16, 0, -.125), (.20, .062, -.03), (.02, .125, -.075), (.07, .070, -.09), (.20, -.062, -.03), (.02, -.125, -.075), (.07, -.070, -.09)]
    ff_ = [(0, 1, 3), (1, 2, 3), (3, 4, 5), (3, 5, 6), (0, 3, 6), (7, 8, 9), (7, 9, 10), (11, 12, 13), (14, 15, 16), (17, 18, 19)]; body = grid_faces(len(ps), k, True)
    for i in range(11):
        o = fast(FV, body, fm.m, True, name="fish"); K.mesh_obj("fin", fins, ff_, fm.m, 0, parent=o)
        for y_ in (-1, 1):
            K.ico(.021, (.365, .043 * y_, .028), eye, 2, parent=o)
        o.scale = (g.uniform(.17, .23),) * 3; fishes.append((o, i / 11 * TAU + g.uniform(-.16, .16), g.uniform(-.13, .13), g.uniform(-.15, .15), g.uniform(0, 6)))
    V = V0.copy(); foam_ = np.zeros(len(V0), np.float32); std = math.sqrt(sum((am * 2 * math.hypot(fx, fy)) ** 2 / 2 for fx, fy, _, _, am in W)); frame(1.0, .70, (0, 0, .45), ("sand", "sandside"))

    def anim(u):
        z = np.zeros_like(X); dx = np.zeros_like(X); dy = np.zeros_like(X); cv = np.zeros_like(X)
        for fx, fy, w, ph, am in W:
            t = 2 * (fx * X + fy * Y) - TAU * w * u + ph; s_, c_ = np.sin(t), np.cos(t); L = math.hypot(fx, fy); z += am * s_; dx += am * fx / L * c_ * .75; dy += am * fy / L * c_ * .75; cv += am * 2 * L * s_ * (L < 40)
        lim = np.clip((1 - np.maximum(np.abs(X), np.abs(Y))) * 7, 0, 1); T = np.stack([X + dx * lim, Y + dy * lim, Z + z], -1).reshape(-1, 3); V[:N * N] = T
        e = T[per]; k_ = np.linspace(0, 1, K_ + 1)[1:, None]; dn = .02; V[N * N:N * N + m_ * K_] = np.stack([np.repeat(e[None, :, 0], K_, 0), np.repeat(e[None, :, 1], K_, 0), e[None, :, 2] + (dn - e[None, :, 2]) * k_], -1).reshape(-1, 3)
        foam_[:N * N] = np.clip((cv.ravel() / std - 1.15) * .55 + (z.ravel() - .030) * 9, 0, 1); me.vertices.foreach_set("co", V.astype(np.float32).ravel()); me.attributes["foam"].data.foreach_set("value", foam_); me.update(); ck.outputs[0].default_value = bck.outputs[0].default_value = u % 1.0
        hh = BH[:, None] * lv; sw = BH[:, None] * lv ** 1.6; cx = B0[:, :1] + sw * (.28 * np.cos(BP)[:, None] + .30 * np.sin(TAU * 2 * u + 1.5 * lv + B0[:, :1] * 3)); cy = B0[:, 1:2] + sw * .28 * np.sin(BP)[:, None]; wd = BW[:, None] * (1 - lv ** 3 * .95)
        q_ = np.stack([np.stack([cx - wd, cy, B0[:, 2:] + hh], -1), np.stack([cx + wd, cy, B0[:, 2:] + hh], -1)], 2); weed.data.vertices.foreach_set("co", q_.astype(np.float32).ravel()); weed.data.update()
        for o, a0, dr, dz, q0 in fishes:
            a = -TAU * u - a0; r = .60 + dr; o.location = (r * math.cos(a), r * math.sin(a) * .92, .60 + dz + .04 * math.sin(2 * a + q0)); o.rotation_euler = (0, .10 * math.cos(2 * a + q0), math.atan2(-math.cos(a) * .92, math.sin(a)) + .13 * math.sin(TAU * 9 * u + q0))
    return anim
