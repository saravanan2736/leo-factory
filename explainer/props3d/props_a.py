"""Objects: light, machine parts, electronics (first set)."""
import math
import random

import kit as K
from kit import TAU
from props_registry import prop

RAD = math.radians


# ------------------------------------------------------------------ worn, machined and cast surfaces
class Net:
    """Short way to write shader nodes for one material."""

    def __init__(s, name):
        s.m = K.D.materials.new(name); s.m.use_nodes = True; s.nt = s.m.node_tree
        s.b = s.nt.nodes["Principled BSDF"]; s.i = s.b.inputs

    def put(s, sock, v):
        if hasattr(v, "links"):
            s.nt.links.new(v, sock)
        else:
            sock.default_value = (*v, 1) if isinstance(v, tuple) and len(v) == 3 and sock.type == "RGBA" else v

    def node(s, kind, *ins, out=0, **props):
        n = s.nt.nodes.new("ShaderNode" + kind)
        for k, v in props.items():
            setattr(n, k, v)
        for k, v in enumerate(ins):
            if v is not None:
                s.put(n.inputs[k], v)
        return n.outputs[out]

    def math(s, op, a, b=0.0, c=0.0, clamp=False):
        return s.node("Math", a, b, c, operation=op, use_clamp=clamp)

    def obj(s):
        return s.node("TexCoord", out="Object")

    def noise(s, vec, scale, detail=5.0, rough=0.6):
        n = s.nt.nodes.new("ShaderNodeTexNoise"); s.put(n.inputs["Vector"], vec)
        n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = detail; n.inputs["Roughness"].default_value = rough
        return n.outputs[0]

    def ramp(s, v, lo, hi, a=0.0, b=1.0):
        n = s.nt.nodes.new("ShaderNodeMapRange"); s.put(n.inputs[0], v)
        for k, q in enumerate((lo, hi, a, b)):
            s.put(n.inputs[k + 1], q)
        return n.outputs[0]

    def mix(s, f, a, b):
        n = s.nt.nodes.new("ShaderNodeMix"); n.data_type = "RGBA"
        s.put(n.inputs[0], f); s.put(n.inputs[6], a); s.put(n.inputs[7], b)
        return n.outputs[2]

    def edge(s, r, lo=0.02, hi=0.22):
        """1 on the edges of the part, 0 on the faces (where paint chips and hands polish)."""
        bv = s.nt.nodes.new("ShaderNodeBevel"); bv.samples = 8; bv.inputs[0].default_value = r
        ge = s.nt.nodes.new("ShaderNodeNewGeometry")
        d = s.nt.nodes.new("ShaderNodeVectorMath"); d.operation = "DOT_PRODUCT"
        s.put(d.inputs[0], bv.outputs[0]); s.put(d.inputs[1], ge.outputs["Normal"])
        return s.ramp(s.math("SUBTRACT", 1.0, d.outputs["Value"]), lo, hi)

    def bump(s, h, strength, dist=0.01, soft=0.0):
        n = s.nt.nodes.new("ShaderNodeBump"); n.inputs["Strength"].default_value = strength; n.inputs["Distance"].default_value = dist
        s.put(n.inputs["Height"], h)
        if soft:                                      # also rounds the hard edges, as on a casting
            bv = s.nt.nodes.new("ShaderNodeBevel"); bv.samples = 8; bv.inputs[0].default_value = soft; s.put(n.inputs["Normal"], bv.outputs[0])
        s.put(s.i["Normal"], n.outputs[0])

    def set(s, **kw):
        for k, v in kw.items():
            s.put(s.i[k.replace("_", " ")], v)
        return s.m


def once(fn):
    """A material is made once per scene."""
    def g(*a):
        k = (fn.__name__, *a)
        if k not in K.MATS:
            K.MATS[k] = fn(*a)
        return K.MATS[k]
    return g


@once
def worn_paint(name, rgb, rough=0.40, coat=0.15, chips=0.5, soft=0.0, grain=70, grain_h=0.10, edge_r=0.02):
    """Machine enamel: slightly uneven, dusty, chipped to bare metal along the edges."""
    n = Net(name); p = n.obj()
    big = n.noise(p, 2.6, 6); fine = n.noise(p, 24, 8, 0.72)
    e = n.edge(edge_r, 0.004, 0.10)
    chip = n.ramp(n.math("ADD", n.math("MULTIPLY", e, chips), n.math("ADD", n.ramp(fine, 0.32, 0.68, 0.0, 0.3), n.ramp(big, 0.35, 0.65, 0.0, 0.2))), 0.79, 0.81)
    nick = n.math("MULTIPLY", n.ramp(n.noise(p, 15, 2), 0.735, 0.745), 0.9 if chips > 0.45 else 0.0)      # knocks on the faces
    chip = n.math("MAXIMUM", chip, nick)
    col = n.mix(n.ramp(big, 0.3, 0.72, 0.0, 0.5), rgb, tuple(c * 0.55 for c in rgb))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(p, 9, 8, 0.7), 0.52, 0.75), 0.22), col, (0.075, 0.062, 0.05))
    n.bump(n.math("SUBTRACT", n.noise(p, grain, 3), n.math("MULTIPLY", chip, 1.2)), grain_h, 0.01, soft)
    return n.set(Base_Color=n.mix(chip, col, (0.30, 0.29, 0.285)), Metallic=n.math("MULTIPLY", chip, 0.9),
                 Roughness=n.ramp(n.noise(p, 6, 9, 0.7), 0.3, 0.7, rough - 0.09, rough + 0.14), Coat_Weight=n.math("MULTIPLY", n.math("SUBTRACT", 1.0, chip), coat),
                 Coat_Roughness=0.16)


@once
def turned(name, rgb, rough=0.30, fold=1, lines=160, depth=0.10, dirt=0.25, dirt_rgb=(0.05, 0.04, 0.03), r0=0.0, r1=0.0, r1_rgb=(0.2, 0.08, 0.03), flank=0.0):
    """Metal faced on a lathe: fine circular tool marks around the local z axis, a little oil and stain.
    fold = the pattern repeats this many times per turn, so a wheel looks the same after 1/fold of a turn.
    r0..r1: inside this radius the metal fades to r1_rgb (rust near the hub)."""
    n = Net(name); x = n.nt.nodes.new("ShaderNodeSeparateXYZ"); n.put(x.inputs[0], n.obj())
    r = n.math("SQRT", n.math("ADD", n.math("MULTIPLY", x.outputs[0], x.outputs[0]), n.math("MULTIPLY", x.outputs[1], x.outputs[1])))
    a = n.math("MULTIPLY", n.math("ARCTAN2", x.outputs[1], x.outputs[0]), float(fold))
    vec = lambda k, w: n.node("CombineXYZ", n.math("MULTIPLY", r, k), n.math("MULTIPLY", n.math("COSINE", a), w), n.math("ADD", n.math("MULTIPLY", n.math("SINE", a), w), x.outputs[2]))  # noqa: E731
    fine = n.noise(vec(lines, 0.35), 1.0, 3); mid = n.noise(vec(lines * 0.16, 0.5), 1.0, 4)
    stain = n.noise(vec(3.0, 0.8), 2.2, 8, 0.68)
    e = n.edge(0.014)
    k = n.math("MULTIPLY", n.ramp(stain, 0.50, 0.72), dirt)
    col = n.mix(n.ramp(mid, 0.3, 0.7, 0.0, 0.45), rgb, tuple(c * 0.62 for c in rgb))
    col = n.mix(k, col, dirt_rgb); met = 1.0; ro = n.ramp(n.math("ADD", n.math("MULTIPLY", fine, 0.5), n.math("MULTIPLY", stain, 0.5)), 0.3, 0.7, rough - 0.09, rough + 0.13)
    col = n.mix(n.math("MULTIPLY", e, 0.55), col, tuple(min(0.8, c * 1.6) for c in rgb))
    if flank:        # surfaces between the teeth: duller and oily, not faced on the lathe
        ge = n.nt.nodes.new("ShaderNodeNewGeometry"); vt = n.nt.nodes.new("ShaderNodeVectorTransform"); vt.vector_type = "NORMAL"; vt.convert_from = "WORLD"; vt.convert_to = "OBJECT"
        n.put(vt.inputs[0], ge.outputs["True Normal"]); sp = n.nt.nodes.new("ShaderNodeSeparateXYZ"); n.put(sp.inputs[0], vt.outputs[0])
        fl = n.ramp(n.math("ABSOLUTE", sp.outputs[2]), 0.45, 0.75, flank, 0.0)
        col = n.mix(fl, col, tuple(c * 0.22 for c in rgb)); ro = n.math("ADD", ro, n.math("MULTIPLY", fl, 0.22))
    if r1:
        ru = n.ramp(n.math("ADD", r, n.math("MULTIPLY", n.math("SUBTRACT", stain, 0.5), 0.10)), r0, r1, 1.0, 0.0)
        col = n.mix(ru, col, r1_rgb); met = n.math("SUBTRACT", 1.0, n.math("MULTIPLY", ru, 0.8)); ro = n.math("MAXIMUM", ro, n.math("MULTIPLY", ru, 0.75))
    n.bump(n.math("ADD", fine, n.math("MULTIPLY", mid, 0.7)), depth, 0.004)
    tg = n.nt.nodes.new("ShaderNodeTangent"); tg.direction_type = "RADIAL"; tg.axis = "Z"; n.put(n.i["Tangent"], tg.outputs[0])
    return n.set(Base_Color=col, Metallic=met, Roughness=ro, Anisotropic=0.55)


@once
def cast_iron(name, rgb=(0.16, 0.155, 0.15), rust=0.35, soft=0.02):
    """Raw sand casting, grey-brown with some rust."""
    n = Net(name); p = n.obj()
    k = n.math("MULTIPLY", n.ramp(n.noise(p, 5, 9, 0.72), 0.45, 0.72), rust)
    n.bump(n.noise(p, 60, 4), 0.35, 0.012, soft)
    return n.set(Base_Color=n.mix(k, rgb, (0.17, 0.065, 0.025)), Metallic=n.math("SUBTRACT", 0.75, k), Roughness=n.ramp(n.noise(p, 12, 6), 0.3, 0.7, 0.42, 0.66))


@once
def ground_steel(name, rgb=(0.40, 0.405, 0.42), rough=0.33, along=(90, 90, 3)):
    """Flat ground steel with straight grinding lines, scratches and light stains (along = low number: line direction)."""
    n = Net(name); p = n.obj()
    st = n.node("Mapping", p, None, None, along); lines = n.noise(st, 1.0, 4, 0.7)
    stain = n.noise(p, 4.5, 8, 0.7); scr = n.ramp(n.noise(n.node("Mapping", p, None, (0.3, 0.7, 0.5), (70, 70, 1.6)), 1.0, 2), 0.70, 0.74)
    e = n.edge(0.016)
    col = n.mix(n.math("MULTIPLY", n.ramp(stain, 0.48, 0.72), 0.55), rgb, (0.12, 0.095, 0.075))
    col = n.mix(n.math("ADD", n.math("MULTIPLY", e, 0.5), n.math("MULTIPLY", scr, 0.3)), col, (0.62, 0.62, 0.63))
    n.bump(n.math("SUBTRACT", lines, scr), 0.14, 0.005)
    return n.set(Base_Color=col, Metallic=1.0, Roughness=n.ramp(n.math("ADD", n.math("MULTIPLY", lines, 0.5), n.math("MULTIPLY", stain, 0.5)), 0.3, 0.7, rough - 0.08, rough + 0.16))


# ------------------------------------------------------------------ bulb
def thin_glass(name, tint=(0.97, 0.98, 0.98), power=1.0, inside=None):
    """Blown glass a hair thick: it reflects at the edges and is otherwise clear (no bending, no dark bands)."""
    n = Net(name); nt = n.nt; out = next(q for q in nt.nodes if q.type == "OUTPUT_MATERIAL")
    lw = nt.nodes.new("ShaderNodeLayerWeight"); lw.inputs[0].default_value = 0.5
    f = n.math("ADD", n.math("MULTIPLY", n.math("POWER", lw.outputs["Facing"], 3.2), 0.62 * power), 0.045 * power)
    tr = nt.nodes.new("ShaderNodeBsdfTransparent"); tr.inputs[0].default_value = (*tint, 1)
    gl = nt.nodes.new("ShaderNodeBsdfGlossy"); gl.inputs["Roughness"].default_value = 0.035; gl.inputs[0].default_value = (0.95, 0.97, 1, 1)
    lp = nt.nodes.new("ShaderNodeLightPath")          # light goes straight through, no dark shadow
    f = n.math("MULTIPLY", f, n.math("SUBTRACT", 1.0, lp.outputs["Is Shadow Ray"]))
    mx = nt.nodes.new("ShaderNodeMixShader"); n.put(mx.inputs[0], f); n.put(mx.inputs[1], tr.outputs[0]); n.put(mx.inputs[2], gl.outputs[0])
    last = mx.outputs[0]
    n.put(out.inputs[0], last)
    return n.m


def halo(r, loc, rgb, strong, m_name="halo"):
    """Soft light around something very hot, as a camera sees it."""
    n = Net(m_name); nt = n.nt; out = next(q for q in nt.nodes if q.type == "OUTPUT_MATERIAL")
    d = nt.nodes.new("ShaderNodeVectorMath"); d.operation = "LENGTH"; n.put(d.inputs[0], n.obj())
    k = n.math("POWER", n.math("SUBTRACT", 1.0, n.math("DIVIDE", d.outputs["Value"], r), clamp=True), 2.6)
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs[0].default_value = (*rgb, 1); em.inputs[1].default_value = 1.7
    tr = nt.nodes.new("ShaderNodeBsdfTransparent"); lp = nt.nodes.new("ShaderNodeLightPath")
    mx = nt.nodes.new("ShaderNodeMixShader"); n.put(mx.inputs[0], n.math("MULTIPLY", n.math("MULTIPLY", k, strong), lp.outputs["Is Camera Ray"]))
    n.put(mx.inputs[1], tr.outputs[0]); n.put(mx.inputs[2], em.outputs[0]); n.put(out.inputs[0], mx.outputs[0])
    o = K.mesh_obj("halo", [(r * math.cos(TAU * i / 48), 0, r * math.sin(TAU * i / 48)) for i in range(48)], [tuple(range(48))], n.m, 0, loc=loc)
    o["nofit"] = 1; o.visible_shadow = o.visible_glossy = o.visible_diffuse = o.visible_transmission = False
    return o


@prop("bulb", swing=16, tags="glowing filament bulb")
def bulb():
    out = K.smooth_profile([(0.0, 2.0), (0.13, 1.988), (0.25, 1.95), (0.41, 1.855), (0.535, 1.71), (0.598, 1.53), (0.592, 1.34), (0.52, 1.14), (0.405, 0.95), (0.305, 0.78), (0.245, 0.63), (0.228, 0.50)], 10)
    K.lathe(out, m=thin_glass("bulbglass"), smooth=180, seg=160)
    # screw base with a real rolled thread
    n, turns, vs, fs = 96, 5, [], []
    prof = [(0.231, 0.545), (0.236, 0.53)] + [(None, 0.505 - i * 0.058 * turns / 60) for i in range(61)] + [(0.222, 0.195), (0.214, 0.165), (0.185, 0.125), (0.155, 0.09)]
    for r, z in prof:
        for k in range(n):
            a = TAU * k / n
            q = r if r is not None else 0.229 + 0.014 * math.cos(TAU * (z / 0.058) - a) * min(1, (0.505 - z) / 0.03, (z - 0.205) / 0.03)
            vs.append((q * math.cos(a), q * math.sin(a), z))
    for j in range(len(prof) - 1):
        fs += [(j * n + k, j * n + (k + 1) % n, (j + 1) * n + (k + 1) % n, (j + 1) * n + k) for k in range(n)]
    K.mesh_obj("cap", vs, fs, K.mat("capbrass", (0.74, 0.55, 0.27), 1, 0.30, wear=0.10), 80)
    K.lathe([(0.157, 0.094), (0.135, 0.05), (0.078, 0.024), (0.0, 0.024)], m=K.mat("vitrite", (0.018, 0.016, 0.022), 0, 0.22))
    K.sphere(0.07, (0, 0, 0.026), K.mat("solder", (0.55, 0.55, 0.57), 1, 0.38, wear=0.1), (1, 1, 0.38), seg=32)
    # glass stem with its pinch, lead wires, support hooks, coiled filament
    stem = thin_glass("stemglass", (0.90, 0.93, 0.92), 1.7)
    K.lathe(K.smooth_profile([(0.205, 0.53), (0.15, 0.565), (0.085, 0.64), (0.055, 0.75), (0.046, 0.87), (0.040, 0.93)], 8), m=stem, smooth=180)
    K.box(0.115, 0.036, 0.13, (0, 0, 0.965), stem, 0.017)
    K.cyl(0.017, 0.24, (0, 0, 1.13), stem, bevel=0.008, verts=24); K.sphere(0.028, (0, 0, 1.255), stem, seg=24)
    wire, moly = K.mat("nickelwire", (0.50, 0.46, 0.41), 1, 0.30), K.mat("moly", (0.42, 0.40, 0.38), 1, 0.35)
    top = 1.475
    for s in (-1, 1):
        K.tube([(0.05 * s, 0, 0.52), (0.034 * s, 0, 0.75), (0.036 * s, 0, 1.02), (0.12 * s, 0, 1.25), (0.232 * s, 0, top - 0.012)], 0.0085, wire)
        K.tube([(0.0, 0, 1.25), (0.05 * s, 0.03, 1.36), (0.085 * s, 0.012, top + 0.028), (0.092 * s, -0.02, top + 0.03)], 0.0038, moly)
        K.sphere(0.014, (0.232 * s, 0, top - 0.004), wire, seg=16)
    pts = []
    for i in range(901):
        u = i / 900; a = u * TAU * 46; x = -0.23 + 0.46 * u
        z = top + 0.030 * (1 - ((abs(x) - 0.088) / 0.142 if abs(x) > 0.088 else (0.088 - abs(x)) / 0.17)) - 0.004
        pts.append((x, 0.0135 * math.cos(a), z + 0.0135 * math.sin(a)))
    K.tube(pts, 0.0042, K.glow("filament", (1.0, 0.50, 0.13), 34), smooth_path=False)
    halo(0.66, (0, 0.045, top), (1.0, 0.40, 0.06), 1.15)
    for x in (-0.12, 0.12):
        K.point((x, -0.03, top + 0.02), 9, (1.0, 0.56, 0.20), 0.03)


# ------------------------------------------------------------------ gears
def gear_pts(teeth, r, fat=1.0):
    """Gear outline with curved flanks, as on a real spur gear (r = pitch radius; fat = tooth thickness factor)."""
    m = 2 * r / teeth
    ro, ri = r + m * 0.95, r - m * 1.15
    prof = ((0.045, ri), (0.105, ri + m * 0.12), (0.150, r - m * 0.55), (0.182, r - m * 0.10), (0.222, r + m * 0.45), (0.272, ro - m * 0.08), (0.300, ro),
            (0.420, ro), (0.448, ro - m * 0.08), (0.498, r + m * 0.45), (0.538, r - m * 0.10), (0.570, r - m * 0.55), (0.615, ri + m * 0.12), (0.675, ri))
    return [(rr * math.cos((i + (u - 0.36) * fat) * TAU / teeth), rr * math.sin((i + (u - 0.36) * fat) * TAU / teeth)) for i in range(teeth) for u, rr in prof]


def circle(r, n=64, x=0.0, y=0.0):
    return [(x + r * math.cos(TAU * i / n), y + r * math.sin(TAU * i / n)) for i in range(n)]


def make_gear(teeth, r, face, body, loc, bore, hub, rim=0, holes=0):
    """Spur gear held on its shaft by a slotted ring nut; rim = inner radius of the toothed rim (then the web inside it is thinner)."""
    g = K.empty(loc); up = (math.pi / 2, 0, 0); shaft = turned("shaft", (0.36, 0.365, 0.38), 0.28, 4, 220, 0.08, 0.15); mod = 2 * r / teeth
    if rim:
        K.extrude(gear_pts(teeth, r, 1.30), face, body, mod * 0.10, rot=up, parent=g, holes=[circle(rim, 128)], seg=2)
        rc = (rim + hub) / 2
        K.extrude(circle(rim + 0.004, 128), face * 0.40, body, 0.004, rot=up, parent=g,
                  holes=[circle(hub * 0.9, 64)] + [circle((rim - hub) * 0.27, 40, rc * math.cos(TAU * (k + 0.5) / holes), rc * math.sin(TAU * (k + 0.5) / holes)) for k in range(holes)])
        for s in (-1, 1):       # sloping fillets between web, rim and hub, as left by the lathe
            y = face * 0.20
            K.lathe([(rim + 0.002, face * 0.46), (rim - 0.012, y + 0.035), (rim - 0.040, y + 0.001)], m=body, axis="Y", parent=g).scale.z = s
            K.lathe([(hub + 0.036, y + 0.001), (hub + 0.012, y + 0.030), (hub - 0.002, face * 0.52)], m=body, axis="Y", parent=g).scale.z = s
    else:
        K.extrude(gear_pts(teeth, r, 1.30), face, body, mod * 0.10, rot=up, parent=g, holes=[circle(hub * 0.95, 64)], seg=2)
    K.extrude(circle(hub, 96), face * 1.32, body, 0.012, rot=up, parent=g, holes=[circle(bore, 64)])
    f = -face * 0.66                                                          # front of the hub
    K.lathe([(bore * 0.99, 0.30), (bore * 0.99, f - 0.060), (bore * 0.90, f - 0.072), (bore * 0.22, f - 0.072), (bore * 0.10, f - 0.045), (0, f - 0.030)], m=shaft, axis="Y", parent=g, smooth=25, rot=(-math.pi / 2, 0, 0)).scale.z = 1
    blk = turned("ringnut", (0.10, 0.10, 0.105), 0.38, 4, 200, 0.08, 0.2); rn = bore * 1.50; w, dp = 0.16, bore * 0.20
    nut = [(q * math.cos(k * TAU / 4 + t), q * math.sin(k * TAU / 4 + t)) for k in range(4) for t, q in [(-w, rn), (-w, rn - dp), (w, rn - dp)] + [(w + (TAU / 4 - 2 * w) * i / 16, rn) for i in range(16)]]
    K.extrude(circle(bore * 1.62, 96), 0.010, shaft, 0.003, (0, f - 0.005, 0), up, g, [circle(bore, 64)])
    K.extrude(nut, 0.042, blk, 0.006, (0, f - 0.031, 0), up, g, [circle(bore, 64)])
    return g


def hull(pts):
    pts = sorted(set(pts)); half = []
    for seq in (pts, pts[::-1]):
        h = []
        for p in seq:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        half += h[:-1]
    return half


@prop("gear", loop=True, frames=96, yaw=-26, swing=4, tags="two meshing steel and bronze gears on a cast bearing plate", cam=dict(height=2.1))
def gear():
    # a quarter turn of the big wheel (8 of 32 teeth) = half a turn of the small one; everything on them repeats exactly
    r1, t1, t2 = 0.66, 32, 16
    r2 = r1 * t2 / t1; d = r1 + r2; ang = RAD(37)
    A = (-0.30, 0, 0.86); B = (A[0] + d * math.cos(ang), 0, A[2] + d * math.sin(ang))
    a = make_gear(t1, r1, 0.20, turned("gearsteel", (0.40, 0.405, 0.42), 0.29, 4, 150, 0.12, 0.35, (0.05, 0.04, 0.03), 0.0, 0.0, (0, 0, 0), 0.75), A, 0.105, 0.20, rim=0.54, holes=8)
    b = make_gear(t2, r2, 0.22, turned("bronze", (0.50, 0.29, 0.105), 0.30, 2, 150, 0.12, 0.45, (0.10, 0.05, 0.02), 0.0, 0.0, (0, 0, 0), 0.85), B, 0.085, 0.155)
    green = worn_paint("machinegreen", (0.075, 0.125, 0.115), 0.44, 0.15, 0.42, 0.02, 45, 0.30)
    ybk = 0.29
    plate = hull([(A[0] + x, A[2] + z) for x, z in circle(0.36, 48)] + [(B[0] + x, B[2] + z) for x, z in circle(0.27, 48)] + [(-0.72, 0.10), (0.72, 0.10)])
    K.extrude(plate, 0.13, green, 0.035, (0, ybk, 0), (math.pi / 2, 0, 0))
    K.rbox(1.72, 0.80, 0.11, 0.09, (0.0, 0.16, 0.055), green, 0.035)
    K.box(1.46, 0.09, 0.07, (0, 0.20, 0.13), green, 0.034)
    blk = K.mat("oiledscrew", (0.055, 0.055, 0.06), 1, 0.36, wear=0.1)
    for x in (-0.72, 0.72):
        K.cyl(0.075, 0.018, (x, -0.12, 0.119), ground_steel("washer"), bevel=0.006); K.cyl(0.050, 0.06, (x, -0.12, 0.155), blk, bevel=0.008, verts=6)
    for (x, _, z), r, n in ((A, 0.25, 6), (B, 0.19, 4)):     # bearing housings with a cap and screws
        K.lathe([(r + 0.03, 0.0), (r, 0.022), (r, 0.062), (r - 0.018, 0.075), (0.0, 0.075)], (x, ybk - 0.062, z), green, axis="Y", rot=(math.pi / 2, 0, 0))
        for k in range(n):
            t = TAU * (k + 0.5) / n
            K.cyl(0.020, 0.03, (x + (r - 0.05) * math.cos(t), ybk - 0.145, z + (r - 0.05) * math.sin(t)), blk, "Y", 0.004, 6)

    def anim(u):
        k = TAU / 4 * u
        a.rotation_euler = (0, k, 0)
        b.rotation_euler = (0, -k * t1 / t2 - (ang * t1 / t2 + ang + math.pi * (1 - 1 / t2)), 0)
    return anim


# ------------------------------------------------------------------ disc brake
def arc_loft(sections, m, parent):
    """Solid swept around the wheel axis: sections = [(angle, [(radius, y), ...]), ...]."""
    return K.loft([[(r * math.cos(a), y, r * math.sin(a)) for r, y in s] for a, s in sections], m, parent=parent, smooth=40)


def round_section(r0, r1, w, c, n=6):
    """Rounded rectangle in (radius, y), radius r0..r1, y -w..w, corner c."""
    c = min(c, w * 0.95, (r1 - r0) * 0.48)
    return [(r0 + r1) / 2 + x and ((r0 + r1) / 2 + x, y) for x, y in K.rrect_pts(r1 - r0, 2 * w, c, n)]


@prop("brake", loop=True, frames=90, yaw=-32, tags="vented brake disc with red caliper on its hub", cam=dict(height=1.5))
def brake():
    Z = 1.08; up = (math.pi / 2, 0, 0)
    rot = K.empty((0, 0, Z))
    holes = [circle(0.44, 96)]
    for k in range(12):
        for j, r in enumerate((0.53, 0.625, 0.72, 0.815)):
            a = TAU * k / 12 + j * 0.13
            holes.append(circle(0.022, 16, r * math.cos(a), r * math.sin(a)))
    face = turned("rotorface", (0.42, 0.42, 0.43), 0.30, 1, 230, 0.16, 0.10, (0.10, 0.08, 0.07), 0.43, 0.505, (0.13, 0.055, 0.025))
    raw = cast_iron("rotoriron", (0.13, 0.12, 0.115), 0.75, 0.0)
    for y in (-0.052, 0.052):
        K.extrude(circle(0.90, 192), 0.044, face, 0.005, (0, y, 0), up, rot, holes)
    vane = K.box(0.44, 0.064, 0.022, (0, 0, 0), raw, 0.003, rot=(0, RAD(24), 0), parent=rot)
    K.ring(vane, 40, 0.665, "Y", parent=rot)
    # hat, hub face, five studs with nuts, grease cap
    K.lathe([(0.47, 0.02), (0.44, -0.075), (0.405, -0.095), (0.392, -0.19), (0.375, -0.215), (0.30, -0.222), (0.15, -0.222)], m=turned("hat", (0.20, 0.185, 0.175), 0.46, 1, 120, 0.25, 0.8, (0.13, 0.05, 0.02)), axis="Y", parent=rot, rot=None)
    K.lathe([(0.155, -0.20), (0.155, -0.262), (0.142, -0.275), (0.118, -0.275)], m=raw, axis="Y", parent=rot)
    K.lathe([(0.118, -0.262), (0.118, -0.330), (0.108, -0.348), (0.05, -0.358), (0, -0.358)], m=K.mat("greasecap", (0.42, 0.41, 0.39), 1, 0.34, wear=0.10), axis="Y", parent=rot, smooth=50)
    nut, stud = K.mat("zincnut", (0.38, 0.36, 0.31), 1, 0.36, wear=0.09), K.mat("stud", (0.16, 0.155, 0.15), 1, 0.42, wear=0.1)
    for k in range(5):
        a = TAU * k / 5 + 0.3; x, z = 0.265 * math.cos(a), 0.265 * math.sin(a)
        K.cyl(0.030, 0.17, (x, -0.30, z), stud, "Y", 0.008, 24, parent=rot)
        for i in range(7):
            K.torus(0.0295, 0.0035, (x, -0.322 - i * 0.009, z), stud, "Y", rot, 24)
        K.cyl(0.052, 0.055, (x, -0.252, z), nut, "Y", 0.007, 6, parent=rot)
    # one cast caliper body bridging the disc
    red = worn_paint("caliperred", (0.33, 0.011, 0.010), 0.42, 0.15, 0.34, 0.018, 60, 0.22)
    cal = K.empty((0, 0, Z)); cal.rotation_euler = (0, RAD(-30), 0)
    H = RAD(37); secs = []
    for i in range(41):
        t = -1 + 2 * i / 40; q = abs(t)
        e = max(0.0, (q - 0.80) / 0.20); e = 1 - math.sqrt(max(0.0, 1 - e * e))        # rounded ends
        r1 = 1.035 - 0.10 * e - 0.02 * q * q; r0 = 0.535 + 0.13 * e + 0.03 * q ** 4; w = 0.262 - 0.075 * e - 0.018 * q * q
        secs.append((H * t, round_section(r0, r1, w, 0.055, 5)))
    body = arc_loft(secs, red, cal)
    K.cut(body, K.lathe([(0, -0.100), (0.935, -0.100), (0.935, 0.100), (0, 0.100)], m=red, axis="Y", parent=cal))      # slot for the disc
    K.cut(body, K.box(0.50, 0.27, 0.42, (0.99, 0, 0), red, 0, parent=cal))                                             # window above the pads
    dark = K.mat("slotdark", (0.03, 0.03, 0.032), 0.4, 0.55)
    for z in (-0.232, 0.232):                                                   # cylinders of the pistons, cast into the outer half
        L = K.lathe([(0.170, 0.0), (0.158, -0.018), (0.150, -0.045), (0.137, -0.058), (0.112, -0.060), (0.104, -0.050), (0.0, -0.050)], (0.765, -0.250, z), red, axis="Y", parent=cal, smooth=50)
        L.rotation_euler = (-math.pi / 2, 0, 0)
    steel, blk = K.mat("calbolt", (0.32, 0.315, 0.30), 1, 0.36, wear=0.09), K.mat("blackox", (0.045, 0.045, 0.05), 1, 0.40, wear=0.1)
    for z in (-0.232, 0.232):                                                   # screwed piston plugs with a key slot
        K.cyl(0.098, 0.02, (0.765, -0.305, z), steel, "Y", 0.006, parent=cal)
        K.cyl(0.040, 0.02, (0.765, -0.3085, z), blk, "Y", 0.002, 6, parent=cal)
    for y in (-0.118, 0.118):                                                   # brake pads: lining and steel back plate
        for (r0, r1, th, dy, mm) in ((0.57, 0.985, 0.022, 0.020 if y > 0 else -0.020, blk), (0.58, 0.93, 0.030, -0.006 if y > 0 else 0.006, K.mat("lining", (0.075, 0.066, 0.058), 0.2, 0.8, bump=(120, 0.5)))):
            pts = [(r1 * math.cos(q), r1 * math.sin(q)) for q in [RAD(-11.5 + 23 * i / 12) for i in range(13)]] + [(r0 * math.cos(q), r0 * math.sin(q)) for q in [RAD(17 - 34 * i / 12) for i in range(13)]]
            K.extrude(pts, th, mm, 0.004, (0, y + dy, 0), up, cal)
    for z in (-0.125, 0.125):                                                   # pins through the pads
        K.cyl(0.015, 0.40, (0.972, 0, z), steel, "Y", 0.004, 24, parent=cal)
    K.box(0.008, 0.19, 0.09, (0.990, 0, 0), K.mat("spring", (0.20, 0.195, 0.185), 1, 0.42, wear=0.08), 0.003, parent=cal)
    for z in (-0.45, 0.45):                                                     # bolts that hold the two halves
        x = 0.80
        K.cyl(0.050, 0.014, (x, -0.250, z), steel, "Y", 0.004, 32, parent=cal); K.cyl(0.036, 0.040, (x, -0.272, z), steel, "Y", 0.006, 6, parent=cal)
    # bleed nipple with its cap, fluid pipe between the halves, rubber hose
    e = K.empty((0.715, -0.15, 0.525), cal); e.rotation_euler = (0, RAD(-37), 0)
    K.cyl(0.034, 0.05, (0, 0, 0.0), steel, "Z", 0.005, 6, parent=e); K.cyl(0.020, 0.07, (0, 0, 0.05), steel, "Z", 0.004, 24, parent=e); K.cyl(0.027, 0.05, (0, 0, 0.09), K.rubber(), "Z", 0.010, 24, parent=e)
    f = K.empty((0, 0, 0), cal); f.rotation_euler = (0, RAD(24), 0)
    K.tube([(1.02, -0.17, 0), (1.085, -0.16, 0), (1.105, -0.09, 0), (1.105, 0.09, 0), (1.085, 0.16, 0), (1.02, 0.17, 0)], 0.012, steel, parent=f)
    for y in (-0.17, 0.17):
        K.cyl(0.027, 0.045, (1.035, y, 0), steel, "X", 0.004, 6, parent=f)
    # knuckle behind the disc, on a workshop stand
    iron = cast_iron("knuckle", (0.12, 0.118, 0.115), 0.55, 0.02); post = worn_paint("standgrey", (0.10, 0.105, 0.115), 0.45, 0.1, 0.40, 0.012, 90, 0.12)
    K.lathe([(0.0, 0.10), (0.30, 0.10), (0.30, 0.19), (0.22, 0.24), (0.20, 0.42), (0.17, 0.46), (0.0, 0.46)], (0, 0, Z), iron, axis="Y").rotation_euler = (-math.pi / 2, 0, 0)
    arm = K.extrude(hull([(x, z) for x, z in circle(0.20, 32)] + [(0.68 + x, z) for x, z in circle(0.13, 32, 0, 0.26)] + [(0.68 + x, z) for x, z in circle(0.13, 32, 0, -0.26)]), 0.10, iron, 0.03, (0, 0.30, Z), up)
    arm.rotation_euler = (math.pi / 2, RAD(-30), 0)
    K.box(0.17, 0.15, Z, (0, 0.40, Z / 2), post, 0.022); K.rbox(0.94, 0.86, 0.06, 0.10, (0, 0.22, 0.03), post, 0.018)
    for x in (-0.35, 0.35):
        K.cyl(0.040, 0.035, (x, -0.10, 0.075), steel, bevel=0.006, verts=6)
    ax, az = 0.98 * math.cos(RAD(30)), 0.98 * math.sin(RAD(30))
    K.tube([(ax * 0.86, 0.26, Z + az * 0.86), (ax * 0.84, 0.40, Z + az * 0.95), (ax * 0.70, 0.52, Z + az * 0.6), (0.36, 0.55, Z - 0.1), (0.13, 0.50, Z - 0.35)], 0.026, K.rubber())
    K.cyl(0.037, 0.07, (ax * 0.86, 0.29, Z + az * 0.86), steel, "Y", 0.006, 6)

    def anim(u):
        rot.rotation_euler = (0, u * TAU, 0)
    return anim


# ------------------------------------------------------------------ satellite
@once
def crinkled_foil(name, rgb):
    """Thermal blanket: thin metal film with sharp creases."""
    n = Net(name); p = n.obj(); w = n.nt.nodes.new("ShaderNodeVectorMath"); w.operation = "ADD"
    n.put(w.inputs[0], p); n.put(w.inputs[1], n.node("Combine" + "XYZ", n.math("MULTIPLY", n.noise(p, 5, 2), 0.18), n.math("MULTIPLY", n.noise(p, 6, 2), 0.18), 0.0))
    h = []
    for sc, k in ((8.0, 1.0), (19.0, 0.45)):
        v = n.nt.nodes.new("ShaderNodeTexVoronoi"); v.feature = "F1"; v.distance = "EUCLIDEAN"; v.inputs["Scale"].default_value = sc; n.put(v.inputs["Vector"], w.outputs[0])
        h.append(n.math("MULTIPLY", v.outputs["Distance"], k))
    n.bump(n.math("ADD", n.math("ADD", h[0], h[1]), n.math("MULTIPLY", n.noise(p, 3, 2), 0.6)), 0.55, 0.05)
    return n.set(Base_Color=n.mix(n.ramp(n.noise(p, 4, 4), 0.35, 0.7), rgb, tuple(c * 0.6 for c in rgb)), Metallic=1.0, Roughness=n.ramp(n.noise(p, 7, 5), 0.3, 0.7, 0.20, 0.36))


@once
def solar_cells(name, cw=0.0867, ch=0.0657):
    """Dark blue cells with cut corners, hair-thin silver fingers and bus bars (object coordinates, x and z)."""
    n = Net(name); s = n.nt.nodes.new("ShaderNodeSeparateXYZ"); n.put(s.inputs[0], n.obj())
    cx, cz = n.math("DIVIDE", s.outputs[0], cw), n.math("DIVIDE", s.outputs[2], ch)
    fx, fz = n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", cx), 0.5)), n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", cz), 0.5))
    gap = n.math("MAXIMUM", n.ramp(fx, 0.474, 0.482), n.ramp(fz, 0.467, 0.477)); gap = n.math("MAXIMUM", gap, n.ramp(n.math("ADD", fx, fz), 0.865, 0.875))
    bus = n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", fz, 0.22)), 0.012, 0.022, 0.55, 0.0)
    w = n.nt.nodes.new("ShaderNodeTexWhiteNoise"); n.put(w.inputs["Vector"], n.node("CombineXYZ", n.math("FLOOR", cx), n.math("FLOOR", cz), 0.3))
    col = n.mix(w.outputs["Value"], (0.006, 0.013, 0.050), (0.011, 0.026, 0.092))
    col = n.mix(bus, col, (0.30, 0.33, 0.38)); col = n.mix(gap, col, (0.20, 0.205, 0.21))
    return n.set(Base_Color=col, Metallic=0.0, Roughness=n.ramp(w.outputs["Value"], 0, 1, 0.22, 0.30), Coat_Weight=0.5, Coat_Roughness=0.12)


@prop("satellite", swing=24, yaw=-24, ground=False, tags="communication satellite, gold foil, solar wings", cam=dict(dist=9.6, height=1.9, look=(0, 0, 1.0)))
def satellite():
    before = set(K.D.objects)
    gold, dkf = crinkled_foil("goldfoil", (0.86, 0.47, 0.13)), crinkled_foil("blackfoil", (0.10, 0.10, 0.11))
    alu, wht = K.cast_alu(), K.mat("thermalwhite", (0.62, 0.62, 0.60), 0, 0.48, bump=(60, 0.05), wear=0.08)
    dark, tape = K.mat("cfrp", (0.030, 0.031, 0.035), 0.2, 0.42, wear=0.08), K.mat("goldtape", (0.62, 0.33, 0.09), 1, 0.36, wear=0.08)
    rnd = random.Random(4)
    # body: frame, then foil blankets a little uneven, taped at the seams
    K.box(0.60, 0.60, 0.98, (0, 0, 1.0), dark, 0.012)

    def blanket(w, h, loc, rz, m, puff=0.022):
        nx, nz = 14, 18; vs, fs = [], []
        for j in range(nz + 1):
            for i in range(nx + 1):
                u, v = i / nx, j / nz; e = min(1, 7 * min(u, 1 - u, v, 1 - v))
                vs.append(((u - 0.5) * w, -puff * e * (0.55 + 0.9 * rnd.random()), (v - 0.5) * h))
        for j in range(nz):
            for i in range(nx):
                q = j * (nx + 1) + i; fs += [(q, q + 1, q + nx + 2), (q, q + nx + 2, q + nx + 1)] if (i + j) % 2 else [(q, q + 1, q + nx + 1), (q + 1, q + nx + 2, q + nx + 1)]
        return K.mesh_obj("foil", vs, fs, m, 180, loc=loc, rot=(0, 0, rz))
    for rz in (0, math.pi / 2, math.pi, -math.pi / 2):
        nx, ny = math.sin(rz), -math.cos(rz)
        for h, z in ((0.50, 1.235), (0.46, 0.745)):
            blanket(0.60, h, (nx * 0.302, ny * 0.302, z), rz, gold)
        K.box(0.60, 0.004, 0.022, (nx * 0.322, ny * 0.322, 0.980), tape, 0.001, rot=(0, 0, rz))
    for x in (-1, 1):
        for y in (-1, 1):
            K.box(0.030, 0.030, 1.0, (0.302 * x, 0.302 * y, 1.0), tape, 0.008)
    for z in (0.50, 1.50):
        K.box(0.67, 0.67, 0.036, (0, 0, z), alu, 0.008)
    # white radiator plates on the side the light falls on, with rivets
    for s in (-1, 1):
        K.box(0.020, 0.40, 0.30, (0.325 * s, 0, 1.29), wht, 0.006)
        K.copies(K.cyl(0.007, 0.006, (0.337 * s, 0.17, 1.41), alu, "X", 0.002, 12), [((0.337 * s, y, z), (0, math.pi / 2, 0)) for y in (-0.17, 0, 0.17) for z in (1.17, 1.41)])
    # solar wings: yoke, drive, three hinged panels each side
    cells = solar_cells("cells"); PW, PH = 0.52, 0.92
    for s in (-1, 1):
        K.cyl(0.050, 0.07, (0.345 * s, 0, 0.99), alu, "X", 0.008, 48); K.cyl(0.026, 0.08, (0.40 * s, 0, 0.99), dark, "X", 0.004, 32)
        for q in (-1, 1):
            K.tube([(0.425 * s, 0, 0.99), (0.545 * s, 0, 0.99 + 0.30 * q)], 0.013, dark, smooth_path=False)
        K.box(0.018, 0.022, 0.64, (0.548 * s, 0, 0.99), dark, 0.004)
        for i in range(2):
            x = s * (0.825 + i * (PW + 0.022))
            K.box(PW, 0.012, PH, (x, 0.0095, 0.99), dark, 0.003)
            K.box(PW - 0.004, 0.006, PH - 0.004, (x, 0, 0.99), cells, 0.001)
            for q in (-1, 1):
                K.box(PW, 0.022, 0.009, (x, 0.004, 0.99 + q * PH / 2), alu, 0.002); K.box(0.008, 0.022, PH, (x + q * (PW / 2 - 0.002), 0.004, 0.99), alu, 0.002)
                K.box(0.040, 0.026, 0.050, (x - s * (PW / 2 + 0.011), 0.004, 0.99 + 0.27 * q), alu, 0.005)       # hinges
            for q in (-0.3, 0.0, 0.3):
                K.tube([(x - PW / 2, 0.022, 0.99 + q), (x + PW / 2, 0.022, 0.99 + q)], 0.007, dark, smooth_path=False)
            K.copies(K.cyl(0.010, 0.006, (x, -0.005, 0.99), alu, "Y", 0.002, 16), [((x + a * PW * 0.25, -0.005, 0.99 + b * 0.2628), (-math.pi / 2, 0, 0)) for a in (-1, 1) for b in (-1, 1)])
    # big dish with ribs behind, feed horn on four struts
    prof = K.smooth_profile([(0.0, 0.0), (0.12, 0.011), (0.24, 0.045), (0.34, 0.092), (0.42, 0.142)], 10)
    D = K.empty((0.0, -0.44, 1.10)); D.rotation_euler = (RAD(76), 0, 0)
    refl = K.mat("dishskin", (0.50, 0.50, 0.485), 0.1, 0.46, bump=(35, 0.04), wear=0.10)
    K.lathe(prof + [(0.424, 0.140), (0.419, 0.132)] + [(r, z - 0.010) for r, z in prof[::-1]], m=refl, parent=D, smooth=60)
    K.torus(0.421, 0.0065, (0, 0, 0.139), alu, parent=D)
    for k in range(12):                                                     # panel joints and ribs
        a = TAU * k / 12; ca, sa = math.cos(a), math.sin(a)
        K.tube([(r * ca, r * sa, z + 0.0002) for r, z in prof[8::3]], 0.0016, K.mat("joint", (0.16, 0.16, 0.16), 0.3, 0.6), smooth_path=False, parent=D)
        K.tube([(r * ca, r * sa, z - 0.018) for r, z in prof[6::3]], 0.009, dark, smooth_path=False, parent=D)
    K.torus(0.16, 0.012, (0, 0, -0.012), dark, parent=D); K.cyl(0.05, 0.16, (0, 0, -0.075), alu, parent=D)
    for k in range(4):
        a = TAU * (k + 0.5) / 4
        K.tube([(0.385 * math.cos(a), 0.385 * math.sin(a), 0.125), (0.040 * math.cos(a), 0.040 * math.sin(a), 0.40)], 0.0065, dark, smooth_path=False, parent=D)
    K.lathe([(0.0, 0.47), (0.030, 0.47), (0.034, 0.462), (0.034, 0.41), (0.050, 0.402), (0.058, 0.372), (0.052, 0.370), (0.034, 0.385), (0.0, 0.385)], m=K.mat("feedgold", (0.80, 0.50, 0.18), 1, 0.27, wear=0.08), parent=D, smooth=40)
    K.lathe([(0.0, 0.075), (0.018, 0.075), (0.026, 0.055), (0.030, 0.0)], m=alu, parent=D)
    # on the front: sun sensor, star tracker, camera; on top: feed cluster and a helix aerial; below: thrusters
    K.box(0.13, 0.05, 0.085, (-0.205, -0.345, 0.625), alu, 0.008); K.cyl(0.027, 0.05, (-0.205, -0.385, 0.625), dark, "Y", 0.004, 48); K.cyl(0.021, 0.006, (-0.205, -0.411, 0.625), K.black_glass(), "Y", 0.002, 48)
    K.box(0.09, 0.035, 0.09, (0.215, -0.335, 0.620), wht, 0.006)
    K.copies(K.box(0.030, 0.006, 0.030, (0.215, -0.355, 0.62), K.black_glass(), 0.002), [((0.215 + x, -0.355, 0.62 + z), (0, 0, 0)) for x in (-0.02, 0.02) for z in (-0.02, 0.02)])
    K.box(0.30, 0.26, 0.05, (0.0, 0.10, 1.54), dkf, 0.012)
    for x in (-0.09, 0.0, 0.09):
        K.lathe([(0.020, 0.0), (0.022, 0.05), (0.040, 0.115), (0.035, 0.115), (0.016, 0.05)], (x, 0.10, 1.565), alu, seg=48)
    for sx in (-1, 1):                                                       # star trackers with sun shades, looking up and out
        e = K.empty((0.21 * sx, -0.17, 1.515)); e.rotation_euler = (RAD(18), RAD(26 * sx), 0)
        K.cyl(0.036, 0.07, (0, 0, 0.035), alu, bevel=0.005, parent=e, verts=48)
        K.lathe([(0.030, 0.07), (0.056, 0.17), (0.051, 0.17), (0.024, 0.075), (0.0, 0.075)], m=dark, parent=e, seg=48)
    K.lathe([(0.055, 0.0), (0.060, -0.03), (0.058, -0.06), (0.105, -0.17), (0.118, -0.235), (0.112, -0.235), (0.098, -0.17), (0.050, -0.06), (0.0, -0.06)], (0, 0, 0.485), K.mat("nozzle", (0.13, 0.115, 0.105), 1, 0.36, wear=0.1), smooth=50)
    for x in (-1, 1):
        for y in (-1, 1):
            K.lathe([(0.015, 0.0), (0.012, -0.02), (0.028, -0.065), (0.024, -0.065), (0.0, -0.02)], (0.25 * x, 0.25 * y, 0.482), K.mat("smallnozzle", (0.35, 0.31, 0.27), 1, 0.34, wear=0.1), seg=32)
    t = K.empty((0, 0, 1.0))                                                 # flies a little tilted
    for o in set(K.D.objects) - before - {t}:
        if o.parent is None:
            o.parent = t; o.location.z -= 1.0
    t.rotation_euler = (RAD(6), RAD(-13), 0)


# ------------------------------------------------------------------ horseshoe magnet
def nail(m, parent=None):
    """Wire nail 1 unit long along -z, head at the top."""
    return K.lathe([(0.0, 0.0), (0.050, -0.002), (0.056, -0.012), (0.050, -0.022), (0.026, -0.030), (0.0225, -0.05), (0.0225, -0.91), (0.013, -0.955), (0.0, -1.0)], m=m, seg=20, parent=parent, smooth=40)


@prop("magnet", swing=16, yaw=-25, tags="red and blue horseshoe magnet with iron filings", cam=dict(height=1.5))
def magnet():
    rnd = random.Random(11); R, r, T = 0.76, 0.40, 0.36; zc = 1.10; cut = 0.42 - zc
    red = worn_paint("magred", (0.30, 0.013, 0.012), 0.47, 0.08, 0.62, 0.0, 34, 0.20, 0.055); blue = worn_paint("magblue", (0.012, 0.036, 0.165), 0.47, 0.08, 0.62, 0.0, 34, 0.20, 0.055)
    pole = ground_steel("polesteel", (0.25, 0.25, 0.255), 0.40, (90, 90, 4))
    up = (math.pi / 2, 0, 0)
    for s, m in ((-1, red), (1, blue)):
        arc = [math.pi / 2 - s * (math.pi / 2) * i / 48 for i in range(49)]
        out = [(R * math.cos(a), R * math.sin(a)) for a in arc] + [(s * R, cut), (s * r, cut)] + [(r * math.cos(a), r * math.sin(a)) for a in arc[::-1]]
        o = K.extrude(out, T, m, 0.026, (0, 0, zc), up)
        tool = K.text("N" if s < 0 else "S", 0.21, 0.028, None, (s * (R + r) / 2, -T / 2, 0.66), font="bold")
        K.cut(o, tool)
        K.text("N" if s < 0 else "S", 0.21, 0.004, K.mat("letterfill", (0.50, 0.48, 0.43), 0, 0.6, bump=(60, 0.2)), (s * (R + r) / 2, -T / 2 + 0.010, 0.66), font="bold")
        K.extrude([(s * (R - 0.004), cut), (s * (R - 0.004), 0.0 - zc), (s * (r + 0.004), 0.0 - zc), (s * (r + 0.004), cut)], T - 0.008, pole, 0.020, (0, 0, zc), up)
    # iron filings bristling from the poles
    fil = K.mat("filings", (0.21, 0.205, 0.20), 1, 0.38)
    vs, fs = [], []

    def spike(p, d, L, w):
        d = K.Vector(d).normalized(); u = d.orthogonal().normalized(); v = d.cross(u); b = len(vs); p = K.Vector(p)
        for q in range(3):
            vs.append(tuple(p + w * (math.cos(TAU * q / 3) * u + math.sin(TAU * q / 3) * v)))
        vs.append(tuple(p + d * L)); fs.extend(((b, b + 1, b + 3), (b + 1, b + 2, b + 3), (b + 2, b, b + 3)))
    for s in (-1, 1):
        cx = s * (R + r) / 2; hx, hy = (R - r) / 2 - 0.004, T / 2 - 0.004
        for i in range(7000):
            side = rnd.random(); t = rnd.uniform(-1, 1)
            if side < 0.5:
                y = hy * rnd.choice((-1, -1, -1, 1)); p = [cx + hx * t, y, 0]; nrm = (0, math.copysign(1, y), 0)
            else:
                x = hx * rnd.choice((-1, 1)); p = [cx + x, hy * t, 0]; nrm = (math.copysign(1, x), 0, 0)
            hgt = 0.02 + abs(rnd.gauss(0, 0.055)) * (0.6 + 0.8 * abs(t) ** 3 + 0.3 * math.sin(9 * t + s)); p[2] = min(hgt, 0.26)
            k = max(0.15, 1 - p[2] / 0.22)
            d = (nrm[0] + rnd.gauss(0, 0.35) + 0.5 * (t if side < 0.5 else 0), nrm[1] + rnd.gauss(0, 0.35) + 0.5 * (t if side >= 0.5 else 0), rnd.gauss(0.05, 0.40))
            spike(p, d, (0.03 + 0.085 * rnd.random()) * k, 0.0030)
        for i in range(420):                                                   # crumbs on the floor around the pole
            a = rnd.uniform(0, TAU); q = rnd.random() ** 2.2 * (0.13 + 0.07 * math.sin(3 * a + s) + 0.05 * math.sin(7 * a))
            spike((cx + (hx + 0.03 + q) * max(-1, min(1, 1.35 * math.cos(a))), (hy + 0.03 + q) * max(-1, min(1, 1.35 * math.sin(a))), 0.005), (rnd.gauss(0, 1), rnd.gauss(0, 1), 0.12), 0.022 + 0.03 * rnd.random(), 0.0035)
    K.mesh_obj("filings", vs, fs, fil, 0)
    # nails held by the poles
    nm = K.mat("nail", (0.36, 0.355, 0.35), 1, 0.30, wear=0.1)
    for (x, y, z), (rx, ry, rz), L in (((-0.46, -0.205, 0.385), (-7, 34, 0), 0.46), ((0.46, -0.205, 0.40), (-9, 26, 0), 0.44), ((0.66, -0.205, 0.33), (-10, -34, 0), 0.40)):
        n = nail(nm); n.location = (x, y, z); n.rotation_euler = (RAD(rx), RAD(ry), RAD(rz)); n.scale = (L, L, L)
