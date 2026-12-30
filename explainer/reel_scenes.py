"""The scenes of the Shorts, built from realistic 3D clips (stage.py): each function draws one moment of one scene.

draw(c, x): c = cairo context, x = X (the segment, the time in it, colours, helpers).
Scene names and their fields are the ones the writers use (world_writer, pc_writer, writer).
"""
import math
import random
import re

import cairo

import stage as S
import typo as T
from stage import (CYAN, FLOOR, GREEN, H, INK, MID, ORANGE, RED, SOFT, TAU, W, WHITE, YELLOW, arrow3d, backdrop, beam, chip, clamp, ease, glow,
                   lerp, metal_text, mix, out, panel, prop, ramp, rrect, spring, tag, tube)


class X:
    """One moment of one segment."""
    def __init__(self, seg, lt, t, short):
        self.seg, self.lt, self.t, self.short = seg, lt, t, short
        self.dur = seg["dur"]; self.talk = seg["talk"]; self.frac = min(1.0, lt / self.dur)
        self.acc, self.acc2, self.studio = short["accent"], short["accent2"], short["studio"]
        self.i, self.fmt = seg["index"], short["format"]

    def at(self, i, n, lo=0.05, hi=0.80):
        """When the i-th of n things appears: spread over the talk, moved to the start of the nearest word."""
        u = self.talk * (lo + (hi - lo) * (i / max(1, n - 1) if n > 1 else 0))
        near = [w[1] for w in self.seg["words"] if abs(w[1] - u) < 0.45]
        return min(near, key=lambda v: abs(v - u)) if near else u

    def since(self, when):
        return self.lt - when

    def cue(self, key, kind, when=0.0, gain=1.0):
        """A sound at this moment of the segment."""
        self.short["cues"][(self.i, key)] = (round(self.seg["start"] + when, 3), kind, gain)

    def get(self, *names, default=""):
        for n in names:
            v = self.seg.get(n)
            if v not in (None, "", []):
                return v
        return default

    def facts(self, n=3):
        f = self.seg.get("facts") or []
        return [str(v) if not isinstance(v, (list, tuple)) else " ".join(map(str, v)) for v in f][:n] if isinstance(f, list) else []


def num(v, d=0.0):
    try:
        return float(re.sub(r"[^\d.\-]", "", str(v)) or d)
    except ValueError:
        return d


# ------------------------------------------------------------------ camera
def camera(x, moves=None, punch=0.035):
    """(zoom, look x, look y): a slow push in, a small punch at every new sentence, and the tiny drift of a held camera."""
    t, lt = x.t, x.lt
    if moves:
        ks = [(q[0] * x.dur if q[0] <= 1 else q[0], *q[1:]) for q in moves]
        z, fx, fy = ks[0][1:]
        for (t0, *a), (t1, *b) in zip(ks, ks[1:]):
            if lt >= t0:
                k = ease(ramp(lt, t0, t1)); z, fx, fy = (lerp(p, q, k) for p, q in zip(a, b))
    else:
        z, fx, fy = 1.0 + 0.055 * x.frac, MID, 800
    for i, s in enumerate(x.seg["sentences"][1:]):
        d = lt - s
        if d > 0:
            z += punch * (1 if i % 2 == 0 else -0.8) * out(d / 0.35) if i < 4 else 0
    fx += 5 * math.sin(t * 0.83) + 3 * math.sin(t * 1.9); fy += 5 * math.sin(t * 0.71 + 1) + 2 * math.sin(t * 2.3)
    return max(0.94, z), fx, fy


class view:
    """with view(c, x, place): the place is painted and everything drawn inside moves with the camera."""
    def __init__(self, c, x, place, cam=None, bright=1.0, punch=0.035):
        self.c, self.x = c, x
        self.z, self.fx, self.fy = camera(x, cam, punch)
        backdrop(c, place, x.t, self.z, (MID - self.fx) * self.z, (800 - self.fy) * self.z, bright, x.i)

    def __enter__(self):
        self.c.save(); self.c.translate(MID, 800); self.c.scale(self.z, self.z); self.c.translate(-self.fx, -self.fy)
        return self

    def __exit__(self, *a):
        self.c.restore()


def fit(kind, w, h):
    """Size that makes an object fill a box of w x h."""
    k = S.clip(kind)
    if not k:
        return min(w, h)
    bw, bh = k.box[2] - k.box[0], k.box[3] - k.box[1]
    return min(w / bw, h / bh) * max(bw, bh)


def put(c, x, kind, cx, foot, w, h, a=1.0, **kw):
    """Object filling a w x h box whose lower edge is at foot (things in the air float in the middle of the box)."""
    k = S.clip(kind); size = fit(kind, w, h)
    if k and k.ground and kw.get("floor", True):
        return prop(c, kind, cx, foot, size, x.t, a, **kw)
    return prop(c, kind, cx, foot - h / 2, size, x.t, a, **kw)


def scenery(x, kind, prefer_studio=None):
    """Real place or colour studio: they alternate, so every cut looks new."""
    p = S.place_for(kind)
    studio = (x.i % 2 == 1) if prefer_studio is None else prefer_studio
    if p == "space":
        return p
    return x.studio if studio or not p else p


def halo(c, x, cx=MID, cy=800, r=560, a=0.20, rgb=None):
    glow(c, cx, cy, r, rgb or x.acc, 0.5 * a * (0.92 + 0.08 * math.sin(x.t * 1.7)))


# ------------------------------------------------------------------ finding an object for scenes that do not name one
KEYS = [(r"spark ?plug", "eng_spark"), (r"plugs?\b|socket|பிளக்", "plug"), (r"outdoor unit|condenser", "ac_out"), (r"indoor unit|\bac unit", "ac"), (r"pressure cooker|cooker|குக்கர்", "cooker"), (r"fridge|refrigerat|ஃப்ரிட்ஜ", "fridge"), (r"microwave", "microwave"), (r"ceiling fan|\bfan\b|மின்விசிறி", "fan"),
        (r"compressor", "motor"), (r"rocket|ராக்கெட்", "rocket"), (r"satellite|செயற்கைக்கோ", "satellite"), (r"\bgps\b", "gps"), (r"planes?\b|aircraft|flights?\b|wings?\b|விமான", "plane"),
        (r"\bevs?\b|electric car", "ev"), (r"\btrain|railway|ரயில்", "train"), (r"\bship|boat|கப்பல்", "ship"), (r"\bbus\b", "bus"), (r"lorry|truck", "truck"), (r"auto ?rickshaw|auto(?= driver| ride| stand)|ஆட்டோ(?!மே)", "auto"),
        (r"\bcar\b|கார்(?![\u0b80-\u0bff])|கார்ல", "car"), (r"\bbike|motorcycle|பைக்", "bike"), (r"brake", "brake"), (r"gear", "gear"), (r"petrol|fuel|diesel|பெட்ரோல்", "fuel"),
        (r"upi|payment|paytm|gpay", "phone_pay"), (r"\batm\b", "atm"), (r"\bcard\b", "card"), (r"bank|வங்கி", "bank"), (r"qr code|\bqr\b", "qr"), (r"money|rupee|₹|பணம்|காசு", "cash"),
        (r"graphics|\bgpu\b", "gpu"), (r"\bram\b", "ram"), (r"\bssd\b", "ssd"), (r"hard disk|\bhdd\b", "hdd"), (r"\bcpu\b|processor|ப்ராசஸர்", "cpu"), (r"motherboard", "board"), (r"server|data cent", "server"),
        (r"router|wi-?fi", "router"), (r"internet|network", "internet"), (r"laptop|computer|\bpc\b|லேப்டாப்|கம்ப்யூட்டர்", "screen"), (r"tower|signal", "tower"), (r"phone|mobile|போன்(?!ற)", "phone"),
        (r"solar|சோலார்", "solar"), (r"batter|பேட்டரி", "battery"), (r"led bulb|\bled\b", "led"), (r"bulb|filament", "bulb"), (r"transformer", "transformer"), (r"volt|current|electric|மின்சார", "pylon"),
        (r"\bmagnets?\b|காந்த", "magnet"), (r"motor", "motor"), (r"lightning|thunder|மின்னல்", "lightning"), (r"rain|monsoon|மழை", "cloud_rain"), (r"cloud|மேக", "cloud"), (r"\bice\b|ஐஸ்", "ice"),
        (r"volcano|lava|magma|எரிமலை", "volcano"), (r"mountain|மலை", "mountain"), (r"ocean|\bsea\b|கடல்", "ocean"), (r"crust|mantle|core of the earth", "earth_cut"), (r"earth|பூமி", "earth"),
        (r"moon|நிலா|சந்திர", "moon"), (r"\bsun|சூரிய", "sun"), (r"stars?\b|நட்சத்திர", "star"), (r"planet|கிரக", "planet"), (r"heart|இதய", "heart"), (r"brain|மூளை", "brain"), (r"blood|ரத்த", "blood"),
        (r"\beyes?\b|retina|கண்ணு|கண்கள்", "eye"), (r"\bears?\b|cochlea|காது", "ear"), (r"virus|germ|வைரஸ்", "virus"), (r"vaccine|injection|தடுப்பூசி", "syringe"), (r"antibod", "antibody"), (r"tablet|medicine|மாத்திரை", "pill"),
        (r"plant|leaf|leaves|photosynth|செடி|இலை", "plant"), (r"tree|மரம்", "tree"), (r"water|தண்ணீ|நீர்", "water"), (r"speaker|ஒலிபெருக்கி", "speaker"), (r"flame|fire|நெருப்பு|தீ(?=[\s,.!?]|யை|யில|$)", "fire"),
        (r"temperature|°c|heat|சூடு|வெப்ப", "thermometer"), (r"molecule|மூலக்கூறு", "molecule"), (r"atom|electron|அணு", "atom"), (r"house|home|வீடு|வீட்ட", "house"), (r"clock|minutes?\b|நேரம்|நேரத்த", "clock"),
        (r"\bac\b|air condition|ஏசி", "ac"), (r"people|person|மனித", "user")]


def _whole(pat):
    """Every alternative must start at the start of a word ("showing" has no wing, "வேகாது" has no ear)."""
    parts, depth, cur = [], 0, ""
    for ch in pat:
        depth += (ch == "(") - (ch == ")")
        if ch == "|" and depth == 0:
            parts.append(cur); cur = ""
        else:
            cur += ch
    return "|".join(q if q.startswith("°") else r"(?<![\w\u0b80-\u0bff])(?:" + q + ")" for q in parts + [cur])


KEYS = [(_whole(pat), kind) for pat, kind in KEYS]


def for_engine(kind):
    """In a bike video a plug is a spark plug and an engine is the cut-open one."""
    return {"plug": "eng_spark", "engine": "eng_run"}.get(kind, kind)


def spoken(x, node):
    """A writer that had no drawing of the topic's own thing picked another one (a plug for a pressure cooker):
    when the voice names the topic and not that drawing, show the topic."""
    top = x.short.get("topic"); k = S.ALIAS.get(str(node), str(node))
    if not top or x.fmt == "engine" or (k == top and k != "ac"):
        return node
    here = " ".join(str(x.seg.get(f) or "") for f in ("text", "caption", "title")).lower(); whole = x.short.get("said", "")
    known = any(q == k for _, q in KEYS); said = lambda kind, t: any(q == kind and re.search(p, t) for p, q in KEYS) or kind.replace("_", " ") in t   # noqa: E731
    if k == "ac" and re.search(r"outdoor unit|condenser", here) and "indoor" not in here and S.exact("ac_out"):
        return "ac_out"
    if said(k, here):
        return node
    return top if said(top, here) or (known and said(top, whole) and not said(k, whole)) else node



def guess(x, *fields):
    """Object that fits the words of this segment, else the main object of the Short."""
    seg = x.seg
    for f in fields or ("caption", "title", "label", "stat", "sub", "note", "text"):
        s = str(seg.get(f) or "").lower()
        for pat, kind in KEYS:
            if s and re.search(pat, s) and S.clip(kind):
                return for_engine(kind) if x.fmt == "engine" else kind
    return x.short["hero"]


# ------------------------------------------------------------------ general scenes
def closeup(c, x, kind, lt, dur):
    """The thing the narrator is naming right now, big, for a second or two."""
    k = lt / dur; z = 1.22 + 0.16 * k - 0.22 * (1 - out(lt / 0.22)); way = 1 if x.i % 2 else -1
    p = S.place_for(kind) or x.studio
    backdrop(c, p, x.t, 1.25 + 0.1 * k, 30 * way * k, 0, 0.9, x.i)
    c.save(); c.translate(MID, 830); c.scale(z, z); c.translate(-MID + 26 * way * (k - 0.5), -830)
    halo(c, x, a=0.2); put(c, x, kind, MID, FLOOR, 930, 700, 1, reflect=0.2); c.restore()


def hook(c, x):
    ns = [n for n in (x.seg.get("nodes") or []) if isinstance(n, str)] or [x.short["hero"]]
    if x.fmt == "pc" and not x.seg.get("nodes"):
        ns = [guess(x, "text", "caption", "sub"), "board"]
    ns[0] = spoken(x, ns[0]); main, others = ns[0], [n for n in ns[1:] if S.clip(n) is not S.clip(ns[0])][:2]
    cam = [(0, 1.42, MID, 880), (0.55, 1.03, MID, 800), (x.dur, 1.13, MID, 815)]
    with view(c, x, S.place_for(main) or x.studio, cam):
        halo(c, x, a=0.22)
        k0 = S.clip(main); wide = bool(k0) and (k0.box[2] - k0.box[0]) > 1.45 * (k0.box[3] - k0.box[1]); k = out(ramp(x.lt, 0.0, 0.5))
        # the star alone first; the others join when the second thought starts: below a wide star, beside a tall one
        t2 = next((q for q in x.seg["sentences"][1:] if 0.8 < q < x.talk * 0.7), x.talk * 0.38); m = ease(ramp(x.lt, t2 - 0.1, t2 + 0.45)) if others else 0
        spots = ((290, FLOOR + 10), (790, FLOOR + 10)) if wide else ((222, 800), (858, 800)); room = 360 if wide else 270
        if not wide:
            for q, n in enumerate(others):
                put(c, x, n, lerp(MID, spots[q][0], out(ramp(x.lt, t2 + q * 0.18, t2 + q * 0.18 + 0.5))), spots[q][1], room, room, ramp(x.lt, t2 + q * 0.18, t2 + q * 0.18 + 0.2), dim=0.12, floor=False, phase=0.3 + q * 0.4, bob=10)
        put(c, x, main, MID, (lerp(FLOOR - 40, 790, m) if wide else lerp(FLOOR, FLOOR + 10, m)) + 60 * (1 - k), lerp(900, 860 if wide else 640, m), lerp(700, 400 if wide else 560, m), 1 if x.i == 0 else min(1, x.lt * 8 + 0.35), reflect=0.2)
        if wide:
            for q, n in enumerate(others):
                a = x.since(t2 + 0.1 + q * 0.22); put(c, x, n, spots[q][0], spots[q][1] + 90 * (1 - out(a / 0.45)), room, room - 20, ramp(a, 0, 0.18), phase=0.3 + q * 0.4, bob=8)
        for q in range(len(others)):
            x.cue(f"o{q}", "pop", t2 + 0.1 + q * 0.2, 0.7)
    x.cue("hit", "impact", 0.0); x.cue("rise", "riser", max(0.2, x.talk - 0.9), 0.6)
    if x.get("sub"):
        tag(c, x.get("sub"), MID, 452, ramp(x.lt, 0.75, 1.0) * (1 - ramp(m, 0, 0.3)), x.acc, 36, True)


def tall(kind):
    k = S.clip(kind)
    return bool(k) and (k.box[2] - k.box[0]) < 0.70 * (k.box[3] - k.box[1])


def cards(c, x, facts, whens, accent, mark="dot", x0=560, w=470, mid=800, size=40):
    """Facts beside a tall object: glass cards that slide in from the right, two lines each if needed."""
    n = len(facts); hs = []
    for f in facts:
        ls = T.wrap(f, size, w - 100, "bold")[:3]; hs.append((ls, 62 + len(ls) * size * 1.18))
    y = mid - (sum(h for _, h in hs) + 24 * (n - 1)) / 2
    for i, (ls, h) in enumerate(hs):
        a = ramp(x.lt, whens[i], whens[i] + 0.4)
        if a > 0:
            k = out(a); xx = x0 + 90 * (1 - k); b = min(1, a * 2.2); panel(c, xx, y, w, h, b, 26); rrect(c, xx, y + 16, 8, h - 32, 4); c.set_source_rgba(*accent, b); c.fill()
            cy = y + h / 2
            if mark == "check":
                c.arc(xx + 46, cy, 20, 0, TAU); c.set_source_rgba(*accent, b); c.fill(); c.move_to(xx + 37, cy + 1); c.line_to(xx + 44, cy + 8); c.line_to(xx + 56, cy - 7)
                c.set_source_rgba(*INK, b); c.set_line_width(5); c.set_line_cap(cairo.LINE_CAP_ROUND); c.stroke()
            else:
                glow(c, xx + 46, cy, 34, accent, 0.5 * b); c.arc(xx + 46, cy, 9, 0, TAU); c.set_source_rgba(*accent, b); c.fill()
            for q, ln in enumerate(ls):
                T.draw(c, ln, xx + 82, cy + (q - (len(ls) - 1) / 2) * size * 1.18, size, WHITE, b, "bold", "left", maxw=w - 100)
        y += h + 24


def object_with_facts(c, x, kind, facts, place=None, mark="dot", accent=None, badge=None):
    """The object alone and big first; then it moves up and the facts slide in under it."""
    acc = accent or x.acc
    if facts and tall(kind):
        n = len(facts); whens = [x.at(i, n, 0.24, 0.80) for i in range(n)]; k = ease(ramp(x.lt, whens[0] - 0.45, whens[0] + 0.15))
        with view(c, x, place or scenery(x, kind), [(0, 1.16, MID, 830), (0.6, 1.0, MID, 800), (x.dur, 1.05, MID, 800)], punch=0.02):
            halo(c, x, lerp(MID, 300, k), 800, 560, 0.20, acc); put(c, x, kind, lerp(MID, 292, k), FLOOR, lerp(900, 500, k), 720, min(1, x.lt * 7 + 0.2), reflect=0.2)
            if badge:
                q = spring(x.since(0.5))
                if q > 0:
                    c.save(); c.translate(lerp(MID + 330, 900, k), 520); c.scale(q, q); warning(c) if badge == "warn" else wrench(c); c.restore(); x.cue("badge", "pop", 0.5)
        cards(c, x, facts, whens, acc, mark, mid=860 if badge else 800)
        for i, w in enumerate(whens):
            x.cue(f"f{i}", "tick", w)
        x.cue("in", "whoosh", 0.0, 0.5)
        return
    n = len(facts); t0 = x.at(0, n, 0.26, 0.82) if n else 1e9
    k = ease(ramp(x.lt, t0 - 0.45, t0 + 0.15)) if n else 0
    room = 84 * n + 16 * (n - 1) if n else 0
    foot = lerp(FLOOR, FLOOR - room - 34, k); hh = lerp(720, 742 - room - 10, k)
    cam = [(0, 1.16, MID, 830), (0.6, 1.0, MID, 800), (x.dur, 1.06, MID, 800)]
    with view(c, x, place or scenery(x, kind), cam, punch=0.02):
        halo(c, x, cy=foot - hh / 2, r=lerp(600, 480, k), a=0.20, rgb=acc)
        put(c, x, kind, MID, foot, lerp(900, 820, k), hh, min(1, x.lt * 7 + 0.2), reflect=0.2)
        if badge:
            q = spring(x.since(0.5)); bx, by = MID + 330, foot - hh * 0.86
            if q > 0:
                c.save(); c.translate(bx, by); c.scale(q, q); warning(c) if badge == "warn" else wrench(c); c.restore(); x.cue("badge", "pop", 0.5)
    for i, f in enumerate(facts):
        when = x.at(i, n, 0.26, 0.82); a = ramp(x.lt, when, when + 0.4)
        chip(c, f, 90, FLOOR - room + 42 + i * 100 + 12, 900, a, acc, mark); x.cue(f"f{i}", "tick", when)
    x.cue("in", "whoosh", 0.0, 0.5)


def warning(c, s=1.0):
    """Metal warning sign."""
    c.save(); c.scale(s, s)
    for o, rgb in ((8, (0, 0, 0)), (0, None)):
        c.move_to(0, -74 + o); c.line_to(78, 60 + o); c.line_to(-78, 60 + o); c.close_path(); c.set_line_join(cairo.LINE_JOIN_ROUND)
        if rgb:
            c.set_source_rgba(0, 0, 0, 0.4); c.set_line_width(26); c.fill_preserve(); c.stroke()
        else:
            g = cairo.LinearGradient(-60, -70, 60, 70); g.add_color_stop_rgb(0, 1, 0.92, 0.45); g.add_color_stop_rgb(0.5, 1, 0.76, 0.08); g.add_color_stop_rgb(1, 0.84, 0.52, 0.02)
            c.set_source(g); c.set_line_width(24); c.fill_preserve(); c.stroke()
    c.set_source_rgb(0.07, 0.06, 0.05); c.set_line_width(15); c.set_line_cap(cairo.LINE_CAP_ROUND); c.move_to(0, -32); c.line_to(0, 16); c.stroke(); c.arc(0, 40, 9, 0, TAU); c.fill(); c.restore()


def wrench(c, s=1.0):
    c.save(); c.scale(s, s); c.arc(3, 8, 72, 0, TAU); c.set_source_rgba(0, 0, 0, 0.35); c.fill(); c.arc(0, 0, 70, 0, TAU)
    g = cairo.LinearGradient(-50, -60, 50, 60); g.add_color_stop_rgb(0, 0.40, 0.92, 0.62); g.add_color_stop_rgb(1, 0.06, 0.52, 0.32); c.set_source(g); c.fill()
    c.move_to(-30, 2); c.line_to(-8, 25); c.line_to(32, -22); c.set_source_rgb(1, 1, 1); c.set_line_width(15); c.set_line_cap(cairo.LINE_CAP_ROUND); c.set_line_join(cairo.LINE_JOIN_ROUND); c.stroke(); c.restore()


def part_of(x):
    node = x.get("node", default=None) or guess(x); k = meant(x, node, f"{x.get('title')} {x.get('caption')}")
    return k if k != node else spoken(x, node)


def part(c, x):
    object_with_facts(c, x, part_of(x), x.facts())


def tip(c, x):
    warn = str(x.get("icon")).lower() == "warn"
    object_with_facts(c, x, spoken(x, x.get("node", default=None) or guess(x)), x.facts(), mark="check", accent=YELLOW if warn else GREEN, badge="warn" if warn else "ok",
                      place="studio_amber" if warn else "studio_green")


PHASES = [(r"new moon|no moon|அமாவாசை", 0.0), (r"crescent|பிறை", 0.22), (r"half|quarter|அரை", 0.5), (r"gibbous", 0.78), (r"full|பௌர்ணமி", 1.0)]


def moon_phase(c, label, box, a=1.0):
    """The shadow that makes a full moon the phase its label names (box = where the moon is on screen)."""
    lit = next((v for p, v in PHASES if re.search(p, str(label).lower())), None)
    if lit is None or lit >= 1 or a <= 0:
        return
    left = bool(re.search(r"wan|last|third|தேய்", str(label).lower()))      # waning: lit on the left
    cx, cy, r = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, max(box[2] - box[0], box[3] - box[1]) / 2 * 1.004
    c.save(); c.arc(cx, cy, r, 0, TAU); c.clip(); c.translate(cx, cy); c.scale(-1 if left else 1, 1)
    for soft, al in ((0.045, 0.40), (0.02, 0.5), (0.0, 0.72)):            # a soft edge between day and night
        x1 = r * (1 - 2 * lit) + r * soft * 2; pts = [math.pi / 2 - math.pi * k / 48 for k in range(49)]
        c.move_to(0, -r * 1.02); c.line_to(-r * 1.1, -r * 1.02); c.line_to(-r * 1.1, r * 1.02); c.line_to(0, r * 1.02)
        for b in pts:
            c.line_to(x1 * math.cos(b), r * 1.02 * math.sin(b))
        c.close_path(); c.set_source_rgba(0.012, 0.014, 0.022, al * a); c.fill()
    c.restore()


MEANT = [(r"compressor", "motor"), (r"condenser|outdoor", "ac_out"), (r"evaporator|expansion|valve|drain", "pipe"), (r"thermostat", "thermometer")]


def meant(x, kind, label):
    """Writers sometimes pick an odd drawing (a bike engine for a fridge's compressor): the label knows better."""
    if x.fmt == "world" and str(kind) in ("engine", "fan", "gear", "wheel", "fire", "pipe", "snow"):
        for pat, k in MEANT:
            if re.search(pat, str(label).lower()) and S.exact(k):
                return k
    return kind


def chain(c, x, items, numbered=False):
    """Things that follow each other: each gets its moment in the middle, then takes its place in the row; at the end
    light runs through the whole row. items = [(object, label), ...]"""
    items = [(meant(x, k, lab), lab) for k, lab in items]
    n = len(items); lead = 0.02; dt = x.talk * 0.84 / n; tight = {1: 330, 2: 330, 3: 300, 4: 262, 5: 226}.get(n, 226)
    y0, y1 = (560, 1040) if n <= 2 else (500, 1096)
    if x.get("sub"):
        y1 -= 64                                  # room for the line below the row
    docks = [((MID if n == 1 else 300 if i % 2 == 0 else 780), lerp(y0, y1, i / max(1, n - 1))) for i in range(n)]
    begin = [x.at(i, n, lead, lead + 0.84 * (n - 1) / n) for i in range(n)]
    allin = begin[-1] + min(dt * 0.72, 1.7); show = ramp(x.lt, allin, allin + 0.5); act = max(i for i in range(n) if x.lt >= begin[i] or i == 0)
    with view(c, x, S.place_for(items[0][0]) or x.studio, None, bright=0.80, punch=0.0):
        for i in range(n - 1):                                       # cables between the places
            k = ramp(x.lt, begin[i + 1] - 0.1, begin[i + 1] + 0.5)
            if k <= 0:
                continue
            (ax, ay), (bx, by) = docks[i], docks[i + 1]
            pts = [(lerp(ax, bx, ease(u / 24)), lerp(ay, by, u / 24)) for u in range(int(24 * k) + 1)]
            beam(c, pts, x.acc, 0.30 + 0.45 * show, 5)
            for j in range(3):
                u = (x.t * 0.75 + j / 3) % 1
                if u <= k:
                    glow(c, lerp(ax, bx, ease(u)), lerp(ay, by, u), 34, x.acc2, 0.95 * (0.35 + 0.65 * show))
        order = [i for i in range(n) if i != act] + [act]
        for i in order:
            s = x.since(begin[i])
            if s < 0 and i > 0:
                continue
            kind, label = items[i]; come = out(ramp(s, 0, 0.45))
            leave = ease(ramp(x.lt, (begin[i + 1] if i + 1 < n else allin) - 0.05, (begin[i + 1] if i + 1 < n else allin) + 0.45))
            px, py = lerp(lerp(MID + 520, MID, come), docks[i][0], leave), lerp(800, docks[i][1], leave)
            size = lerp(1.0, 0.0, leave); w = lerp(tight, 740, size); h = lerp(tight * 0.86, 520, size)
            quiet = 0.0 if i == act else 0.50 * (1 - show)
            if size > 0.05:
                halo(c, x, px, py, 460, 0.25 * size)
            box = put(c, x, kind, px, py + h / 2 - (18 if size < 0.5 else 0), w, h, come, dim=quiet, floor=False, bob=4 if size < 0.5 else 7, phase=i * 0.37)
            if S.ALIAS.get(kind, kind) == "moon":
                moon_phase(c, label, box, come)
            ly = lerp(py + h / 2 + 24, 1130, size); fs = lerp(30, 50, size)
            if label:
                tag(c, label, px, ly, come, x.acc, fs, i == act and size > 0.5, maxw=lerp(430, 940, size))
            if numbered:
                bx, by = px - w * 0.46, py - h * 0.46; r = lerp(30, 46, size)
                c.arc(bx, by, r, 0, TAU); c.set_source_rgba(*x.acc2, come); c.fill(); T.draw(c, str(i + 1), bx, by, r * 1.25, INK, come)
            x.cue(f"n{i}", "whoosh" if i else "pop", max(0, begin[i]), 0.7)
    if x.get("sub") and show > 0:
        tag(c, x.get("sub"), MID, 1212, show, x.acc2, 34, True)
        x.cue("sub", "ding", allin, 0.5)


def flow(c, x):
    ns = [n for n in (x.seg.get("nodes") or []) if isinstance(n, str)][:5] or [x.short["hero"]]
    ls = x.seg.get("labels") or []
    chain(c, x, [(n, str(ls[i]) if i < len(ls) else n.replace("_", " ").upper()) for i, n in enumerate(ns)])


def steps(c, x):
    it = [i for i in (x.seg.get("items") or []) if isinstance(i, (list, tuple)) and len(i) >= 2][:5]
    chain(c, x, [(str(a), str(b)) for a, b, *_ in it] or [(x.short["hero"], "")], True)


def cycle(c, x):
    """Steps on a ring that turns like a round table: the one being told comes to the front."""
    st = [s for s in (x.seg.get("steps") or []) if isinstance(s, dict)][:6] or [{"node": x.short["hero"], "label": ""}]
    st = [{**q, "node": meant(x, q.get("node"), q.get("label"))} for q in st]
    n = len(st); begin = [x.at(i, n, 0.02, 0.02 + 0.80 * (n - 1) / n) for i in range(n)]
    act = max([i for i in range(n) if x.lt >= begin[i]] or [0]); turn = act - 1 + out(ramp(x.lt, begin[act], begin[act] + 0.55), 3) if act else 0
    end = begin[-1] + 1.6
    turn += max(0, x.lt - end) * 0.45                                     # at the end it keeps going round
    rx, ry, cy = 360, 150, 760
    with view(c, x, S.place_for(st[0].get("node")) or x.studio, None, bright=0.82, punch=0.0):
        ring = [(MID + rx * math.cos(TAU * k / 72), cy + ry * math.sin(TAU * k / 72)) for k in range(73)]
        beam(c, ring, x.acc, 0.5, 5)
        for j in range(3):
            b = x.t * 1.1 + j * TAU / 3; glow(c, MID + rx * math.cos(b), cy + ry * math.sin(b), 40, x.acc2, 0.8)
        spots = []
        for i, s in enumerate(st):
            b = math.pi / 2 - (i - turn) * TAU / n; spots.append((math.sin(b), i, MID + rx * math.cos(b), cy + ry * math.sin(b)))
        for z, i, px, py in sorted(spots):
            f = (z + 1) / 2; a = out(ramp(x.lt, begin[0] + i * 0.06, begin[0] + i * 0.06 + 0.4)); size = lerp(170, 460, f ** 2.2)
            node = st[i].get("node") or x.short["hero"]
            box = put(c, x, node, px, py + size * 0.46 + 6 * f, size, size * 0.86, a, dim=0.62 * (1 - f) ** 0.8, floor=False, bob=4, phase=i * 0.3)
            if S.ALIAS.get(node, node) == "moon":
                moon_phase(c, st[i].get("label"), box, a)
        lab = str(st[int(round(turn)) % n].get("label") or "")
        tag(c, lab, MID, 1130, 1.0, x.acc, 50, True)
        for i in range(n):
            x.cue(f"c{i}", "whoosh", max(0, begin[i]), 0.6)
        T.draw(c, f"{int(round(turn)) % n + 1} / {n}", MID, 1212, 34, SOFT, 0.9, "bold")
    if x.get("center"):
        tag(c, x.get("center"), MID, 470, ramp(x.lt, 0.6, 0.9), x.acc2, 36)


def titled(sd, x):
    """The object a card's own title names, else the one the script chose."""
    t = str(sd.get("title") or "").lower()
    return next((k for p, k in KEYS if x.fmt != "engine" and re.search(p, t) and S.exact(k)), None) or sd.get("node") or x.short["hero"]


def compare(c, x):
    """Split screen; the side being talked about lights up; at the end the verdict."""
    sides = [x.seg.get("left") or {}, x.seg.get("right") or {}]
    sides = [s if isinstance(s, dict) else {"title": str(s)} for s in sides]
    verdict = str(x.get("verdict") or ""); tb = x.at(1, 2, 0.0, 0.44); te = x.talk * (0.84 if verdict else 1.2)
    sets = [x.studio, "studio_amber" if x.studio != "studio_amber" else "studio_blue"]; cols = [x.acc, x.acc2]
    split = 795 + 34 * (ease(ramp(x.lt, 0.35, 0.8)) - 2 * ease(ramp(x.lt, tb - 0.25, tb + 0.25)) + ease(ramp(x.lt, te - 0.2, te + 0.3)))
    c.set_source_rgb(0.01, 0.012, 0.02); c.paint()
    backdrop(c, x.studio, x.t, 1.0, bright=0.25)
    for s, sd in enumerate(sides):
        come = out(ramp(x.lt, s * 0.12, s * 0.12 + 0.5)); y0, y1 = (396, split - 7) if s == 0 else (split + 7, 1200)
        on = (1 - ramp(x.lt, tb - 0.2, tb + 0.2)) if s == 0 else ramp(x.lt, tb - 0.2, tb + 0.2)
        on = max(on, ramp(x.lt, te, te + 0.3)); c.save(); c.translate((-1 if s == 0 else 1) * 1100 * (1 - come), 0)
        rrect(c, 34, y0, W - 68, y1 - y0, 40); c.clip()
        bg = S.place(sets[s]); c.save(); c.translate(MID, y0 + (y1 - y0) * 0.36); k = 1.0 + 0.03 * math.sin(x.t * 0.5 + s); c.scale(k, k)
        c.set_source_surface(bg, -bg.get_width() / 2, -700); c.paint(); c.restore()
        c.set_source_rgba(0, 0.005, 0.02, 0.50 * (1 - on)); c.paint()
        halo(c, x, 280, (y0 + y1) / 2, 300, 0.30 * on, cols[s])
        put(c, x, titled(sd, x), 280, y1 - 30, 410, y1 - y0 - 60, 1.0, dim=0.45 * (1 - on), phase=s * 0.5)
        T.draw(c, str(sd.get("title") or ""), 760, y0 + 62, 50, mix(SOFT, cols[s], on), 1, "title", maxw=520, outline=0.04, outline_rgb=INK, outline_a=0.7)
        fs = [str(f) for f in (sd.get("facts") or [])][:3]; t0 = 0.5 if s == 0 else tb + 0.1; t1 = (tb if s == 0 else min(te, x.talk)) - 0.3
        for i, f in enumerate(fs):
            when = lerp(t0, max(t0 + 0.4, t1), i / max(1, len(fs))); a = out(ramp(x.lt, when, when + 0.35)); yy = y0 + 142 + i * (y1 - y0 - 176) / max(1, len(fs))
            if a > 0:
                glow(c, 532, yy, 26, cols[s], 0.6 * a); c.arc(532, yy, 8, 0, TAU); c.set_source_rgba(*cols[s], a); c.fill()
                lines = T.wrap(f, 37, 440, "bold")[:2]
                for q, ln in enumerate(lines):
                    T.draw(c, ln, 560 + 26 * (1 - a), yy + (q - (len(lines) - 1) / 2) * 42, 37, WHITE, a, "bold", "left", maxw=452, shadow=0.05)
            x.cue(f"s{s}{i}", "tick", when, 0.7)
        c.restore()
        if come > 0.98:
            rrect(c, 34, y0, W - 68, y1 - y0, 40); c.set_source_rgba(*mix((0.5, 0.55, 0.62), cols[s], on), 0.35 + 0.6 * on); c.set_line_width(3 + 2.5 * on); c.stroke()
    q = spring(x.since(0.45), 0.5)
    if q > 0:
        c.save(); c.translate(MID, split); c.scale(q, q); c.arc(0, 8, 70, 0, TAU); c.set_source_rgba(0, 0, 0, 0.45); c.fill()
        c.arc(0, 0, 68, 0, TAU); g = cairo.LinearGradient(-40, -60, 40, 60); g.add_color_stop_rgb(0, 0.95, 0.96, 0.98); g.add_color_stop_rgb(0.5, 0.52, 0.56, 0.63); g.add_color_stop_rgb(1, 0.86, 0.89, 0.93); c.set_source(g); c.fill()
        c.arc(0, 0, 56, 0, TAU); g = cairo.LinearGradient(0, -56, 0, 56); g.add_color_stop_rgb(0, 0.92, 0.16, 0.15); g.add_color_stop_rgb(1, 0.52, 0.02, 0.04); c.set_source(g); c.fill(); T.draw(c, "VS", 0, 0, 52); c.restore()
        x.cue("vs", "impact", 0.45, 0.6)
    if verdict:
        a = ramp(x.lt, te, te + 0.3)
        if a > 0:
            tag(c, verdict, MID, 1212, a, x.acc2, 44, True); x.cue("verdict", "ding", te)


def wave(c, x):
    """Ribbons of light moving like the real wave; the label sits on glass."""
    ws = [w for w in (x.seg.get("waves") or []) if isinstance(w, dict)][:3] or [{"label": x.get("caption"), "freq": 2}]
    n = len(ws); top, bot = 440, 1190; lane = (bot - top) / n; cols = [x.acc, x.acc2, (1.0, 0.36, 0.55)]
    kind = guess(x, "caption", "sub", "text")
    with view(c, x, x.studio, None, bright=0.62, punch=0.0):
        put(c, x, kind, MID, FLOOR, 720, 600, 0.9, dim=0.62)
        for i, w in enumerate(ws):
            when = x.at(i, n, 0.02, 0.62); a = ramp(x.lt, when, when + 0.6)
            if a <= 0:
                continue
            f = clamp(num(w.get("freq"), 2), 0.4, 10); amp = clamp(num(w.get("amp"), 0.8), 0.15, 1); cy = top + lane * (i + 0.56); hh = lane * 0.30 * amp
            col = cols[i % 3]
            for s in range(7):          # thin threads side by side make the ribbon
                pts = [(-20 + 1120 * u / 110, cy + hh * (1 - 0.07 * abs(s - 3)) * math.sin(u / 110 * f * TAU * 1.5 - x.t * (2.4 + f * 0.7) + (s - 3) * 0.055) * math.sin(math.pi * clamp(u / 110 * 1.02)) ** 0.35) for u in range(int(110 * out(a, 2)) + 1)]
                beam(c, pts, col, (0.85 if s == 3 else 0.20) * min(1, a * 2), 4.5 if s == 3 else 2.0, s == 3)
            tag(c, w.get("label"), MID if n == 1 else 300, cy - lane * 0.36, a, col, 38)
            if n == 1 and a >= 1:
                lam = 1120 / (f * 1.5); xa = MID - lam / 2; k = ramp(x.lt, when + 1.2, when + 1.6)
                if k > 0:
                    for d in (-1, 1):
                        arrow3d(c, MID, cy + hh + 74, MID + d * lam / 2 * k, cy + hh + 74, WHITE, k, 16)
                    tag(c, x.get("marker", default="1 WAVELENGTH"), MID, cy + hh + 132, k, WHITE, 32)
            x.cue(f"w{i}", "zap", when, 0.5)
    if x.get("sub"):
        tag(c, x.get("sub"), MID, 1216, ramp(x.lt, x.talk * 0.55, x.talk * 0.55 + 0.3), x.acc2, 34, True)


def orbit(c, x):
    bs = [b for b in (x.seg.get("bodies") or []) if isinstance(b, dict)][:3] or [{"node": "moon", "label": "MOON"}]
    cy, tilt = 800, 0.40; n = len(bs)
    with view(c, x, "space", [(0, 1.35, MID, 800), (0.8, 1.0, MID, 800), (x.dur, 1.08, MID, 800)], punch=0.02):
        halo(c, x, r=520, a=0.22)
        items = []
        for i, b in enumerate(bs):
            r = 300 + (440 - 300) * (i / max(1, n - 1)) if n > 1 else 390; when = x.at(i, n, 0.05, 0.45); a = ramp(x.lt, when, when + 0.5)
            ang = 0.9 + i * 2.2 + x.t * 0.75 * clamp(num(b.get("speed"), 1), 0.2, 2.5) / (1 + i * 0.4)
            items.append((math.sin(ang), i, b, r, ang, a)); x.cue(f"b{i}", "whoosh", when, 0.5)
        for z, i, b, r, ang, a in items:                      # the far half of each path, behind the centre
            beam(c, [(MID + r * math.cos(math.pi + math.pi * k / 40), cy + r * tilt * math.sin(math.pi + math.pi * k / 40)) for k in range(41)], x.acc, 0.30 * a, 2.6)

        def body(z, i, b, r, ang, a):
            px, py = MID + r * math.cos(ang), cy + r * tilt * math.sin(ang); size = 190 * (0.82 + 0.26 * (z + 1) / 2)
            beam(c, [(MID + r * math.cos(ang - k * 0.035), cy + r * tilt * math.sin(ang - k * 0.035)) for k in range(16)], x.acc2, 0.55 * a, 4)
            put(c, x, b.get("node") or "moon", px, py + size / 2, size, size, a, dim=0.25 * (1 - z) / 2, floor=False, bob=0)
            tag(c, b.get("label"), px, py + size * 0.62, a, x.acc, 30)
        for it in sorted(items):
            if it[0] < 0:
                body(*it)
        put(c, x, x.get("center", default="earth"), MID, cy + 205, 410, 410, 1, floor=False, bob=3)
        for z, i, b, r, ang, a in items:
            beam(c, [(MID + r * math.cos(math.pi * k / 40), cy + r * tilt * math.sin(math.pi * k / 40)) for k in range(41)], x.acc, 0.55 * a, 3)
        for it in sorted(items):
            if it[0] >= 0:
                body(*it)
    if x.get("sub"):
        tag(c, x.get("sub"), MID, 1200, ramp(x.lt, x.talk * 0.5, x.talk * 0.5 + 0.3), x.acc2, 36, True)


def gears(c, x):
    te = [max(6, int(num(v, 12))) for v in (x.seg.get("teeth") or [12, 36])][:2]; te = te if len(te) == 2 else [te[0], te[0] * 3]
    ls = [str(v) for v in (x.seg.get("labels") or [])] + ["", ""]
    order = (0, 1) if te[0] <= te[1] else (1, 0); small, big = te[order[0]], te[order[1]]
    with view(c, x, "garage" if x.i % 2 == 0 else x.studio, [(0, 1.3, MID, 800), (0.6, 1.02, MID, 800), (x.dur, 1.10, MID, 790)], punch=0.02):
        halo(c, x, a=0.18); put(c, x, "gear", MID, FLOOR - 190, 880, 560, 1, rate=1.6, reflect=0.2)
    turns = x.lt * 0.9
    for j, (lab, teeth, v, col) in enumerate(((ls[order[0]] or "SMALL GEAR", small, turns * big / max(1, small), x.acc2), (ls[order[1]] or "BIG GEAR", big, turns, x.acc))):
        when = x.at(j, 2, 0.12, 0.42); a = ramp(x.lt, when, when + 0.4)
        if a <= 0:
            continue
        xx = 60 + j * 490; k = out(a); panel(c, xx, 1010 + 40 * (1 - k), 470, 176, k, 26, col)
        T.draw(c, lab, xx + 235, 1048 + 40 * (1 - k), 34, col, k, "bold", maxw=430)
        metal_text(c, f"{v:.1f}", xx + 150, 1122 + 40 * (1 - k), 76, k, 210); T.draw(c, "TURNS", xx + 345, 1108 + 40 * (1 - k), 30, SOFT, k, "bold"); T.draw(c, f"{teeth} TEETH", xx + 345, 1146 + 40 * (1 - k), 26, SOFT, k * 0.8, "bold")
        x.cue(f"g{j}", "pop", when)
    if x.get("sub"):
        tag(c, x.get("sub"), MID, 1222, ramp(x.lt, x.talk * 0.6, x.talk * 0.6 + 0.3), x.acc2, 34, True)


def forces(c, x):
    fs = [f for f in (x.seg.get("forces") or []) if isinstance(f, dict)][:4] or [{"dir": "up", "label": "FORCE"}]
    kind = spoken(x, x.get("node", default=None) or guess(x)); cy = 800; cols = {"up": GREEN, "down": RED, "left": YELLOW, "right": CYAN}; motion = str(x.get("motion")).lower()
    k0 = S.clip(kind); size = fit(kind, 560, 420); bw, bh = (k0.box[2] - k0.box[0], k0.box[3] - k0.box[1]) if k0 else (1, 1); m = size / max(bw, bh); hw, hh = bw * m / 2, bh * m / 2
    with view(c, x, S.place_for(kind) or x.studio, [(0, 1.25, MID, 800), (0.6, 1.0, MID, 800), (x.dur, 1.05, MID, 800)], punch=0.015):
        if motion in ("left", "right", "up", "down"):
            rnd = random.Random(5); c.set_line_cap(cairo.LINE_CAP_ROUND)
            for i in range(26):          # air rushing past
                L = rnd.uniform(90, 260); sp = rnd.uniform(900, 1700); al = rnd.uniform(0.10, 0.34)
                if motion in ("left", "right"):
                    q = (rnd.uniform(0, 1700) - x.t * sp) % 1700 - 300; q = q if motion == "right" else W - q; yy = rnd.uniform(430, 1180)
                    g = cairo.LinearGradient(q, 0, q + L, 0); c.move_to(q, yy); c.line_to(q + L, yy)
                else:
                    q = (rnd.uniform(0, 1700) + x.t * sp) % 1700 - 300; q = q if motion == "up" else H - q; xx = rnd.uniform(40, 1040)
                    g = cairo.LinearGradient(0, q, 0, q + L); c.move_to(xx, q); c.line_to(xx, q + L)
                g.add_color_stop_rgba(0, 1, 1, 1, 0); g.add_color_stop_rgba(0.5, 1, 1, 1, al); g.add_color_stop_rgba(1, 1, 1, 1, 0); c.set_source(g); c.set_line_width(rnd.uniform(2, 5)); c.stroke()
        halo(c, x, cy=cy, r=460, a=0.22)
        shake = 2.5 if motion == "up" else 0
        if S.ALIAS.get(kind, kind) == "rocket":
            flame(c, x, MID, cy + hh * 0.93, 130, 330)
        put(c, x, kind, MID + shake * math.sin(x.t * 47), cy + hh, 560, 420, min(1, x.lt * 7), floor=False, bob=5)
        for i, f in enumerate(fs):
            d = str(f.get("dir", "up")).lower(); when = x.at(i, len(fs), 0.08, 0.72); g = out(ramp(x.lt, when, when + 0.5)); v = clamp(num(f.get("size"), 0.8), 0.35, 1)
            if g <= 0:
                continue
            dx, dy = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}.get(d, (0, -1)); col = cols.get(d, x.acc)
            sx, sy = MID + dx * (hw * 0.82), cy + dy * (hh * 0.86); room = (cy - 470 - hh * 0.86) if d == "up" else (1140 - cy - hh * 0.86) if d == "down" else (MID - 50 - hw * 0.82)
            L = max(110, room) * v * g * (1 + 0.035 * math.sin(x.t * 6 + i)); arrow3d(c, sx, sy, sx + dx * L, sy + dy * L, col, 1, 40)
            if dy:
                tag(c, f.get("label"), MID, clamp(sy + dy * (L + 38), 440, 1185), g, col, 40)
            else:
                tag(c, f.get("label"), clamp(sx + dx * L * 0.52, 190, 890), sy - 74, g, col, 36, maxw=400)
            x.cue(f"a{i}", "whoosh", when, 0.8)
    if x.get("sub") and not any(str(q.get("dir")).lower() == "down" for q in fs):      # the arrow down needs that place
        tag(c, x.get("sub"), MID, 1222, ramp(x.lt, x.talk * 0.7, x.talk * 0.7 + 0.3), x.acc2, 34, True)


def flame(c, x, cx, top, w, h, a=1.0):
    """Rocket exhaust: white-hot core, orange plume, flicker (light only, added to the picture)."""
    t = x.t; glow(c, cx, top + h * 0.35, h * 0.9, (1.0, 0.42, 0.10), 0.55 * a)
    for i in range(16):
        u = i / 15; fl = 1 + 0.10 * math.sin(t * 41 + i * 1.7) + 0.06 * math.sin(t * 67 + i); r = w * (0.42 + 0.50 * u) * fl
        rgb = mix((1.0, 0.92, 0.72), (1.0, 0.34, 0.06), min(1, u * 1.5)); glow(c, cx + 5 * math.sin(t * 29 + i), top + h * u * 0.92, r, rgb, 0.62 * (1 - u) ** 0.8 * a, r * 1.3)
    glow(c, cx, top + 10, w * 0.6, (1, 0.98, 0.92), 0.9 * a)


def layers(c, x):
    ls = [q for q in (x.seg.get("layers") or []) if isinstance(q, dict)][:6] or [{"label": "LAYER"}]
    n = len(ls); names = " ".join(str(q.get("label")) for q in ls).lower(); begin = [x.at(i, n, 0.04, 0.80) for i in range(n)]
    act = max([i for i in range(n) if x.lt >= begin[i]] or [0])
    cols = [x.acc, x.acc2, (0.98, 0.42, 0.40), (0.45, 0.90, 0.62), (0.74, 0.58, 1.0), (1.0, 0.86, 0.42)]
    if re.search(r"crust|mantle", names) and S.exact("earth_cut"):
        with view(c, x, "space", [(0, 1.3, MID, 760), (0.8, 1.0, MID, 800), (x.dur, 1.06, MID, 800)], punch=0.0):
            halo(c, x, cy=640, r=430, a=0.35, rgb=ORANGE); put(c, x, "earth_cut", MID, 880, 520, 470, 1, bob=3)
        h = min(76, 300 / n - 8)
        for i, q in enumerate(ls):
            a = ramp(x.lt, begin[i], begin[i] + 0.35); layer_bar(c, q, 70, 905 + i * (h + 9), 940, h, a, cols[i % 6], i == act); x.cue(f"l{i}", "tick", begin[i])
        return
    sky = "sphere" in names
    with view(c, x, "space" if sky else x.studio, None, bright=0.8, punch=0.0):
        if not sky:
            put(c, x, guess(x, "caption", "text"), MID, FLOOR, 800, 640, 0.9, dim=0.66)
        y0, y1 = 430, 1200; gap = (y1 - y0) / n; hh = min(gap - 26, 132); d = min(46, gap * 0.34)
        if sky:
            g = cairo.LinearGradient(0, 420, 0, H); g.add_color_stop_rgba(0, 0.05, 0.12, 0.40, 0.0); g.add_color_stop_rgba(0.35, 0.10, 0.36, 0.85, 0.55); g.add_color_stop_rgba(1, 0.55, 0.82, 1.0, 0.92); c.set_source(g); c.rectangle(-200, 300, W + 400, H); c.fill()
        for i in range(n - 1, -1, -1):
            s = x.since(begin[i]); k = out(ramp(s, 0, 0.5))
            if k <= 0:
                continue
            on = 1.0 if i == act else 0.35; yy = y0 + gap * i + d - 260 * (1 - k); xx = 110 + (26 if i == act else 0); w = 830; col = cols[i % 6]
            c.move_to(xx, yy); c.line_to(xx + w, yy); c.line_to(xx + w + d * 1.2, yy - d); c.line_to(xx + d * 1.2, yy - d); c.close_path()      # top of the slab
            c.set_source_rgba(*mix(col, WHITE, 0.35), (0.42 + 0.3 * on) * k); c.fill()
            c.move_to(xx + w, yy); c.line_to(xx + w + d * 1.2, yy - d); c.line_to(xx + w + d * 1.2, yy - d + hh); c.line_to(xx + w, yy + hh); c.close_path(); c.set_source_rgba(*mix(col, INK, 0.66), 0.85 * k); c.fill()
            g = cairo.LinearGradient(0, yy, 0, yy + hh); g.add_color_stop_rgba(0, *mix(col, INK, 0.18), (0.62 + 0.3 * on) * k); g.add_color_stop_rgba(1, *mix(col, INK, 0.62), (0.70 + 0.25 * on) * k)
            c.rectangle(xx, yy, w, hh); c.set_source(g); c.fill_preserve(); c.set_source_rgba(*mix(col, WHITE, 0.5), (0.3 + 0.6 * on) * k); c.set_line_width(2 + 2 * on); c.stroke()
            note = str(ls[i].get("note") or ""); T.draw(c, str(ls[i].get("label") or ""), xx + 34, yy + hh * (0.36 if note and hh > 84 else 0.5), 44, WHITE, k, "title", "left", maxw=w * (0.9 if hh > 84 or not note else 0.5), shadow=0.05)
            if note:
                T.draw(c, note, xx + 34 if hh > 84 else xx + w - 30, yy + hh * (0.74 if hh > 84 else 0.5), 33, SOFT, k, "bold", "left" if hh > 84 else "right", maxw=w * (0.92 if hh > 84 else 0.42))
            if i == act:
                glow(c, xx + w / 2, yy + hh / 2, 460, col, 0.16, 120)
            x.cue(f"l{i}", "thump", begin[i], 0.6)


def layer_bar(c, q, xx, yy, w, h, a, col, on):
    if a <= 0:
        return
    k = out(a); panel(c, xx - 60 * (1 - k), yy, w, h, k, 18, col if on else None, k=0.80 if on else 0.6); rrect(c, xx - 60 * (1 - k) + 16, yy + h * 0.22, h * 0.56, h * 0.56, 10); c.set_source_rgba(*col, k); c.fill()
    T.draw(c, str(q.get("label") or ""), xx + 30 + h * 0.62, yy + h / 2, min(38, h * 0.52), WHITE, k, "title", "left", maxw=w * 0.46)
    T.draw(c, str(q.get("note") or ""), xx + w - 26, yy + h / 2, min(32, h * 0.44), col if on else SOFT, k, "bold", "right", maxw=w * 0.42)


def circuit(c, x):
    load, src = x.get("load", default="bulb"), x.get("source", default="battery"); on_t = x.at(1, 3, 0.05, 0.62); on = x.lt >= on_t; k = ramp(x.lt, on_t, on_t + 0.25)
    x0, x1, y0, y1 = 170, 910, 640, 1000 if x.get("sub") else 1060; cop = (0.92, 0.42, 0.20)
    with view(c, x, x.studio, None, bright=0.62 + 0.38 * k, punch=0.0):
        sw = (x0, 830); loop = [(MID - 150, y1), (x0, y1), (x0, sw[1] + 80)]; loop2 = [(x0, sw[1] - 80), (x0, y0), (MID - 150, y0)]; loop3 = [(MID + 150, y0), (x1, y0), (x1, y1), (MID + 150, y1)]
        for l_ in (loop, loop2, loop3):
            tube(c, l_, cop, 20)
        ang = -0.62 * (1 - out(k)); ex, ey = sw[0] + 160 * math.sin(ang) * -1, sw[1] + 80 - 160 * math.cos(ang)
        tube(c, [(sw[0], sw[1] + 80), (ex, ey)], (0.80, 0.83, 0.88), 18)
        for yy in (sw[1] + 80, sw[1] - 80):
            c.arc(sw[0], yy, 20, 0, TAU); g = cairo.RadialGradient(sw[0] - 6, yy - 6, 2, sw[0], yy, 20); g.add_color_stop_rgb(0, 1, 0.95, 0.8); g.add_color_stop_rgb(1, 0.60, 0.40, 0.12); c.set_source(g); c.fill()
        if on:
            path = [(MID - 150, y1), (x0, y1), (x0, y0), (MID, y0), (x1, y0), (x1, y1), (MID + 150, y1)]; seg = list(zip(path, path[1:])); per = sum(math.dist(a, b) for a, b in seg)
            for j in range(22):
                d = ((x.t * 0.16 + j / 22) % 1) * per
                for a_, b in seg:
                    L = math.dist(a_, b)
                    if d <= L:
                        glow(c, lerp(a_[0], b[0], d / L), lerp(a_[1], b[1], d / L), 26, (0.35, 0.86, 1.0), 0.95 * k); break
                    d -= L
            glow(c, MID, y0 - 60, 520, (1.0, 0.84, 0.5), 0.55 * k)
            if x.since(on_t) < 0.16:
                glow(c, x0, sw[1] - 80, 130, (0.7, 0.9, 1.0), 1)
        put(c, x, load, MID, y0 + 110, 420, 380, 1, dim=0.62 * (1 - k), rate=1.0 if on else 0.0); put(c, x, src, MID, y1 + 90, 330, 250, 1)
        tag(c, x.get("load_label", default=str(load).upper()), MID + 300, y0 - 70, 1, x.acc, 34, maxw=330); tag(c, x.get("source_label", default=str(src).upper()), MID, y1 + 128, 1, x.acc, 34)
        tag(c, "SWITCH ON" if on else "SWITCH OFF", x0 + 150, sw[1], 1, GREEN if on else RED, 32)
    x.cue("click", "click", on_t); x.cue("hum", "zap", on_t + 0.05, 0.7)
    if x.get("sub"):
        tag(c, x.get("sub"), MID, 1236, ramp(x.lt, on_t + 1.0, on_t + 1.3), x.acc2, 34, True)


# ------------------------------------------------------------------ balls (molecules)
_BALL = {}


def ball(rgb, n=128):
    """A glossy ball, shaded once and reused."""
    import numpy as np
    key = tuple(round(v, 2) for v in rgb)
    if key not in _BALL:
        yy, xx = np.mgrid[0:n, 0:n]; u, v = (xx - n / 2 + 0.5) / (n / 2 - 1), (yy - n / 2 + 0.5) / (n / 2 - 1); r2 = u * u + v * v; z = np.sqrt(np.clip(1 - r2, 0, 1))
        L = np.array([-0.48, -0.62, 0.62]); L = L / np.linalg.norm(L); d = np.clip(u * L[0] + v * L[1] + z * L[2], 0, 1)
        h = L + np.array([0, 0, 1]); h /= np.linalg.norm(h); sp = np.clip(u * h[0] + v * h[1] + z * h[2], 0, 1) ** 70
        rim = (1 - z) ** 3; base = np.array(key)[None, None] * (0.16 + 0.92 * d[..., None]) + 0.95 * sp[..., None] + rim[..., None] * (0.30 * np.array(key) + 0.12)
        soft = np.exp(-(((u + 0.30) / 0.34) ** 2 + ((v + 0.46) / 0.20) ** 2)); base += 0.22 * soft[..., None]
        al = np.clip((1 - np.sqrt(r2)) * n / 2, 0, 1); s = cairo.ImageSurface(cairo.FORMAT_ARGB32, n, n)
        a = np.ndarray((n, n, 4), np.uint8, s.get_data(), strides=(s.get_stride(), 4, 1)); b = np.clip(base, 0, 1) * al[..., None] * 255
        a[..., 0], a[..., 1], a[..., 2], a[..., 3] = b[..., 2], b[..., 1], b[..., 0], al * 255; s.mark_dirty(); _BALL[key] = s
    return _BALL[key]


def draw_ball(c, x, y, r, rgb, a=1.0):
    s = ball(rgb); k = r / 64; c.save(); c.translate(x, y); c.scale(k, k); c.set_source_surface(s, -64, -64); c.get_source().set_filter(cairo.FILTER_BILINEAR); c.paint_with_alpha(a); c.restore()


def glass_box(c, x0, y0, x1, y1, a=1.0, edge=(0.75, 0.90, 1.0), back=True):
    if back:
        rrect(c, x0, y0, x1 - x0, y1 - y0, 34); c.set_source_rgba(0.55, 0.75, 0.95, 0.10 * a); c.fill()
        return
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for k, v in ((0, 0.30), (0.18, 0.06), (0.5, 0.02), (0.82, 0.05), (1, 0.20)):
        g.add_color_stop_rgba(k, 1, 1, 1, v * a)
    rrect(c, x0, y0, x1 - x0, y1 - y0, 34); c.set_source(g); c.fill_preserve(); c.set_source_rgba(*edge, 0.75 * a); c.set_line_width(5); c.stroke()
    rrect(c, x0 + 9, y0 + 9, x1 - x0 - 18, y1 - y0 - 18, 27); c.set_source_rgba(1, 1, 1, 0.22 * a); c.set_line_width(2); c.stroke()
    c.move_to(x0 + 34, y0 + 60); c.line_to(x0 + 34, y1 - 90); c.set_source_rgba(1, 1, 1, 0.38 * a); c.set_line_width(9); c.set_line_cap(cairo.LINE_CAP_ROUND); c.stroke()


def bounce(u):
    """Endless to-and-fro between 0 and 1."""
    u = u % 2
    return u if u <= 1 else 2 - u


def particles(c, x):
    mode = str(x.get("mode", default="heat")).lower(); x0, y0, x1, y1 = 150, 450, 930, 1040; n = 26; rnd = random.Random(4); r = 36
    seeds = [(rnd.random() * 2, rnd.random() * 2, rnd.uniform(0.7, 1.35), rnd.uniform(0.7, 1.35), rnd.random()) for _ in range(n)]
    lat = [(x0 + 118 + (i % 6) * 109, y1 - 58 - (i // 6) * 76) for i in range(n)]
    labels = [str(v) for v in (x.seg.get("labels") or [])]
    if mode == "states":
        cuts = [x.at(i, 3, 0.02, 0.68) for i in range(3)]; liq, gas = ease(ramp(x.lt, cuts[1], cuts[1] + 0.9)), ease(ramp(x.lt, cuts[2], cuts[2] + 0.9)); st = 2 if gas > 0.5 else 1 if liq > 0.5 else 0
        names = labels if len(labels) >= 3 else ["SOLID", "LIQUID", "GAS"]
        with view(c, x, x.studio, None, bright=0.85, punch=0.0):
            glass_box(c, x0, y0, x1, y1); col = mix(mix((0.62, 0.88, 1.0), (0.16, 0.52, 1.0), liq), (0.92, 0.95, 1.0), gas)
            for i, (a, b, va, vb, z) in enumerate(seeds):
                j = 5 * (1 + 2 * liq); lx, ly = lat[i][0] + j * math.sin(x.t * 19 + i * 2), lat[i][1] + j * math.cos(x.t * 23 + i * 3)
                qx, qy = x0 + r + (x1 - x0 - 2 * r) * bounce(a + x.t * 0.16 * va), y1 - r - 200 * bounce(b + x.t * 0.20 * vb)
                gx, gy = x0 + r + (x1 - x0 - 2 * r) * bounce(a + x.t * 0.62 * va), y0 + r + (y1 - y0 - 2 * r) * bounce(b + x.t * 0.70 * vb)
                px, py = lerp(lerp(lx, qx, liq), gx, gas), lerp(lerp(ly, qy, liq), gy, gas); draw_ball(c, px, py, r * lerp(1, 0.82, gas), col)
            glass_box(c, x0, y0, x1, y1, back=False)
            for i, nm in enumerate(names[:3]):
                w = 280; xx = 90 + i * 305; on = i == st; panel(c, xx, 1080, w, 92, 1, 24, x.acc if on else None, k=0.85 if on else 0.5); T.draw(c, nm, xx + w / 2, 1126, 42, x.acc if on else SOFT, 1 if on else 0.7, maxw=w - 40)
                x.cue(f"s{i}", "pop", cuts[i])
        return
    if mode == "pressure":
        q = ease(ramp(x.lt, x.talk * 0.18, x.talk * 0.55)); top = lerp(y0 + 40, y0 + 330, q)
        with view(c, x, x.studio, None, punch=0.0):
            glass_box(c, x0, y0, x1, y1); hot = mix((0.30, 0.66, 1.0), (1.0, 0.36, 0.16), q)
            for i, (a, b, va, vb, z) in enumerate(seeds):
                sp = 0.35 + 0.75 * q; draw_ball(c, x0 + r + (x1 - x0 - 2 * r) * bounce(a + x.t * sp * va), top + 34 + r + (y1 - top - 34 - 2 * r) * bounce(b + x.t * sp * vb * 1.2), r, hot)
            for (a, b, w_, h_) in ((MID - 34, y0 - 130, 68, top - y0 + 132), (x0 + 8, top - 24, x1 - x0 - 16, 54)):         # steel piston
                g = cairo.LinearGradient(a, 0, a + w_, 0)
                for k_, v in ((0, 0.34), (0.16, 0.92), (0.42, 0.62), (0.7, 0.80), (1, 0.28)):
                    g.add_color_stop_rgb(k_, v, v * 1.01, v * 1.05)
                rrect(c, a, b, w_, h_, 10); c.set_source(g); c.fill()
            glass_box(c, x0, y0, x1, y1, back=False)
            for d in (-1, 1):
                arrow3d(c, MID + d * 260, y0 - 20, MID + d * 260, y0 - 20 + 160 * (0.4 + 0.6 * q), x.acc2, ramp(x.lt, x.talk * 0.12, x.talk * 0.2), 36)
        tag(c, x.get("note", default="LESS SPACE = MORE PRESSURE"), MID, 1130, ramp(x.lt, x.talk * 0.5, x.talk * 0.5 + 0.3), x.acc2, 40, True); x.cue("press", "whoosh", x.talk * 0.18); x.cue("ding", "thump", x.talk * 0.55)
        return
    heat = ease(ramp(x.lt, 0.4, x.talk * 0.85)); lo, hi = num(x.get("from", default=20), 20), num(x.get("to", default=100), 100); up = hi >= lo
    hot = heat if up else 1 - heat; col = mix((0.25, 0.60, 1.0), (1.0, 0.34, 0.12), hot); val = lerp(lo, hi, heat)
    with view(c, x, x.studio, None, punch=0.0):
        halo(c, x, cy=760, r=620, a=0.20 + 0.25 * hot, rgb=col); glass_box(c, x0, y0, x1, y1)
        for i, (a, b, va, vb, z) in enumerate(seeds):          # the faster they are, the further they have travelled
            sp0, sp1 = (0.10, 0.95) if up else (0.95, 0.10); T1, T0 = x.talk * 0.85, 0.4; q = clamp(x.lt, T0, T1); trav = sp0 * x.lt + (sp1 - sp0) * ((q - T0) ** 2 / (2 * (T1 - T0)) + max(0, x.lt - T1))
            draw_ball(c, x0 + r + (x1 - x0 - 2 * r) * bounce(a + trav * va), y0 + r + (y1 - y0 - 2 * r) * bounce(b + trav * vb * 1.15), r, col)
        glass_box(c, x0, y0, x1, y1, back=False)
    panel(c, 90, 1070, 340, 124, 1, 28, col); metal_text(c, f"{val:.0f}°C", 260, 1132, 80, 1, 300, col); tag(c, labels[0] if labels else ("HOTTER = FASTER" if up else "COLDER = SLOWER"), 715, 1132, ramp(x.lt, 0.8, 1.1), col, 36, maxw=540)
    x.cue("heat", "riser", 0.4, 0.7)


def dial(c, cx, cy, r, lo, hi, val, unit="", label="", acc=ORANGE, red_from=0.78, t=0.0, a=1.0):
    """A real-looking instrument: turned metal ring, black face, lit needle, glass."""
    for k in range(120):
        b = TAU * k / 120; v = 0.46 + 0.40 * math.sin(b * 2 + 0.9) + 0.10 * math.sin(b * 5); c.arc(cx, cy, r * 1.09, b, b + TAU / 110); c.set_source_rgba(v, v * 1.01, v * 1.05, a); c.set_line_width(r * 0.16); c.stroke()
    c.arc(cx, cy, r * 1.02, 0, TAU); g = cairo.RadialGradient(cx, cy - r * 0.2, r * 0.1, cx, cy, r * 1.02); g.add_color_stop_rgba(0, 0.085, 0.095, 0.12, a); g.add_color_stop_rgba(1, 0.012, 0.014, 0.02, a); c.set_source(g); c.fill()
    a0, a1 = math.pi * 0.78, math.pi * 2.22; at = lambda u: lerp(a0, a1, u)   # noqa: E731
    c.arc(cx, cy, r * 0.93, at(red_from), at(1)); c.set_source_rgba(0.95, 0.12, 0.10, a); c.set_line_width(r * 0.055); c.stroke()
    span = hi - lo; step = next(s for s in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000, 10000, 1e5, 1e6, 1e7, 1e9) if span / s <= 10.01); m = max(1, round(span / step))
    for i in range(m * 5 + 1):
        b = at(i / (m * 5)); big = i % 5 == 0; c.move_to(cx + r * 0.95 * math.cos(b), cy + r * 0.95 * math.sin(b)); q = 0.80 if big else 0.88; c.line_to(cx + r * q * math.cos(b), cy + r * q * math.sin(b)); c.set_source_rgba(0.95, 0.97, 1.0, a * (1 if big else 0.6)); c.set_line_width(r * (0.022 if big else 0.010)); c.stroke()
        if big:
            v = lo + step * (i // 5); T.draw(c, f"{v:g}" if abs(v) < 10000 else f"{v / 1000:g}k", cx + r * 0.65 * math.cos(b), cy + r * 0.65 * math.sin(b), r * 0.13, WHITE, a, "bold")
    u = clamp((val - lo) / max(1e-9, span)); b = at(u) + 0.006 * math.sin(t * 37)
    glow(c, cx + r * 0.5 * math.cos(b), cy + r * 0.5 * math.sin(b), r * 0.34, acc, 0.45 * a)
    for off, rgb, al in ((r * 0.03, (0, 0, 0), 0.5), (0, (1.0, 0.24, 0.10), 1)):
        c.move_to(cx - r * 0.16 * math.cos(b) - r * 0.028 * math.sin(b), cy + off - r * 0.16 * math.sin(b) + r * 0.028 * math.cos(b)); c.line_to(cx + r * 0.86 * math.cos(b), cy + off + r * 0.86 * math.sin(b)); c.line_to(cx - r * 0.16 * math.cos(b) + r * 0.028 * math.sin(b), cy + off - r * 0.16 * math.sin(b) - r * 0.028 * math.cos(b)); c.close_path(); c.set_source_rgba(*rgb, al * a); c.fill()
    c.arc(cx, cy, r * 0.10, 0, TAU); g = cairo.RadialGradient(cx - r * 0.03, cy - r * 0.03, 1, cx, cy, r * 0.1); g.add_color_stop_rgba(0, 0.75, 0.78, 0.84, a); g.add_color_stop_rgba(1, 0.12, 0.13, 0.16, a); c.set_source(g); c.fill()
    if unit:
        T.draw(c, unit, cx, cy + r * 0.36, r * 0.12, SOFT, a, "bold", maxw=r * 0.7)
    if label:
        T.draw(c, label, cx, cy - r * 0.30, r * 0.095, SOFT, a * 0.85, "bold", maxw=r * 0.8)
    c.save(); c.arc(cx, cy, r * 1.01, 0, TAU); c.clip(); c.arc(cx - r * 0.25, cy - r * 0.95, r * 1.15, 0, TAU); g = cairo.LinearGradient(0, cy - r, 0, cy + r * 0.2); g.add_color_stop_rgba(0, 1, 1, 1, 0.20 * a); g.add_color_stop_rgba(1, 1, 1, 1, 0.015 * a); c.set_source(g); c.fill(); c.restore()


def show_number(v, like):
    """v written the way the script wrote the final number."""
    s = str(like); dec = len(m.group(1)) if (m := re.search(r"\.(\d+)", s)) else 0
    return f"{v:,.{dec}f}" if ("," in s or abs(num(s)) >= 10000) else f"{v:.{dec}f}"


def gauge(c, x):
    lo, hi, val = num(x.get("min", default=0)), num(x.get("max", default=100), 100), num(x.get("value", default=70)); hi = hi if hi > lo else lo + 1; val = clamp(val, lo, hi)
    t0, t1 = 0.35, min(x.talk * 0.55, 2.6); k = ramp(x.lt, t0, t1); u = ease(k); wob = 0.03 * math.exp(-4 * max(0, x.lt - t1)) * math.sin(18 * (x.lt - t1)) if x.lt > t1 else 0
    v = lerp(lo, val, u) + wob * (hi - lo); kind = guess(x, "label", "caption", "sub", "text")
    with view(c, x, scenery(x, kind, True), None, bright=0.8, punch=0.02):
        put(c, x, kind, 250, 1176, 330, 320, ramp(x.lt, 0.5, 0.9), dim=0.05); dial(c, MID + 40, 745, 290, lo, hi, v, str(x.get("unit")), str(x.get("label")), x.acc, t=x.t)
    a = ramp(x.lt, 0.2, 0.5); panel(c, 470, 1060, 540, 136, a, 30, x.acc); metal_text(c, f"{show_number(val if k >= 1 else v, x.get('value', default=val))} {x.get('unit')}".strip(), 740, 1128, 84, a, 490, x.acc, x.lt)
    x.cue("up", "riser", t0, 0.8); x.cue("stop", "impact", t1, 0.6)
    if x.get("sub"):
        tag(c, x.get("sub"), MID, 1236, ramp(x.lt, t1 + 0.4, t1 + 0.7), x.acc2, 34, True)


def timeline(c, x):
    ps = [p for p in (x.seg.get("points") or []) if isinstance(p, dict)][:6] or [{"year": "", "label": ""}]
    n = len(ps); begin = [x.at(i, n, 0.03, 0.84) for i in range(n)]; act = max([i for i in range(n) if x.lt >= begin[i]] or [0]); pos = act - 1 + out(ramp(x.lt, begin[act], begin[act] + 0.6), 3) if act else 0; gap = 330
    with view(c, x, x.studio, None, bright=0.72, punch=0.0):
        put(c, x, guess(x, "caption", "text"), 790, FLOOR, 520, 520, 1, dim=0.25); y = lambda i: 760 + (i - pos) * gap   # noqa: E731
        c.save(); c.rectangle(0, 400, W, 820); c.clip()
        beam(c, [(150, y(0) - 400), (150, y(n - 1) + 400)], (0.6, 0.7, 0.85), 0.35, 4); beam(c, [(150, y(0) - 400), (150, y(pos))], x.acc, 1, 7)
        for i, p in enumerate(ps):
            d = abs(i - pos); f = clamp(1 - d); yy = y(i); a = clamp(1.25 - d * 0.75)
            if a <= 0 or yy < 380 or yy > 1240:
                continue
            col = mix((0.65, 0.72, 0.82), x.acc, f); glow(c, 150, yy, 60 + 50 * f, col, 0.7 * a); c.arc(150, yy, 17 + 7 * f, 0, TAU); c.set_source_rgba(*col, a); c.fill(); c.arc(150, yy, 8, 0, TAU); c.set_source_rgba(*INK, a); c.fill()
            panel(c, 210, yy - 92, lerp(430, 560, f), 184, a, 28, x.acc if f > 0.5 else None); metal_text(c, str(p.get("year", "")), 210 + lerp(430, 560, f) / 2, yy - 28, lerp(74, 104, f), a, 480, x.acc if f > 0.5 else None, x.lt)
            T.draw(c, str(p.get("label", "")), 210 + lerp(430, 560, f) / 2, yy + 52, 38, WHITE, a, "bold", maxw=lerp(390, 520, f))
        c.restore()
        for i in range(n):
            x.cue(f"y{i}", "whoosh", begin[i], 0.6)
    if x.get("sub"):
        tag(c, x.get("sub"), MID, 1222, ramp(x.lt, x.talk * 0.7, x.talk * 0.7 + 0.3), x.acc2, 34, True)


def bars(c, x):
    """Glass tubes filling with glowing liquid; the numbers stop exactly on the true value."""
    it = [i for i in (x.seg.get("items") or []) if isinstance(i, dict)][:5] or [{"label": "", "value": 1}]
    vals = [abs(num(i.get("value"))) for i in it]; mx = max(vals) or 1; pos = [v for v in vals if v > 0] or [1]; n = len(it); log = bool(x.seg.get("log")) or mx / min(pos) > 150
    size = [(math.log10(v + 1) / math.log10(mx + 1) if log else v / mx) for v in vals]; top, base = 520, 1070; w = min(150, 760 / n); cols = [x.acc, x.acc2, (1.0, 0.36, 0.50), (0.42, 0.92, 0.60), (0.72, 0.56, 1.0)]
    slot = 940 / n; kind = guess(x, "caption", "note", "text")
    with view(c, x, scenery(x, kind, True), None, bright=0.75, punch=0.0):
        put(c, x, kind, MID, FLOOR, 760, 600, 0.95, dim=0.66)
        for i, (q, v, s) in enumerate(zip(it, vals, size)):
            when = x.at(i, n, 0.04, 0.60); k = out(ramp(x.lt, when, when + 1.1), 3); come = ramp(x.lt, when - 0.25, when + 0.1); cx = 70 + slot * (i + 0.5); col = cols[i % 5]
            if come <= 0:
                continue
            x0, h = cx - w / 2, base - top; fill = max(w * 0.42, (h - 8) * s) * k; y = base - fill
            rrect(c, x0, top, w, h, w / 2); c.set_source_rgba(0.02, 0.03, 0.05, 0.50 * come); c.fill()
            c.save(); rrect(c, x0 + 7, top + 7, w - 14, h - 14, w / 2 - 7); c.clip()
            g = cairo.LinearGradient(x0, 0, x0 + w, 0)
            for p, m, e in ((0, INK, 0.55), (0.22, WHITE, 0.10), (0.38, WHITE, 0.38), (0.55, col, 0.0), (1, INK, 0.62)):
                g.add_color_stop_rgba(p, *mix(col, m, e), 0.96 * come)
            c.move_to(x0, base); c.line_to(x0, y)
            for u in range(13):
                c.line_to(x0 + w * u / 12, y + 5 * math.sin(u * 0.9 + x.t * 5 + i))
            c.line_to(x0 + w, base); c.close_path(); c.set_source(g); c.fill()
            rnd = random.Random(i)
            for _ in range(7):
                b = (rnd.random() + x.t * rnd.uniform(0.10, 0.25)) % 1; c.arc(x0 + w * rnd.uniform(0.2, 0.8), base - fill * b, rnd.uniform(3, 7), 0, TAU); c.set_source_rgba(1, 1, 1, 0.32 * (1 - b)); c.fill()
            c.restore(); glow(c, cx, y, w * 1.1, col, 0.50 * come * min(1, k * 2))
            rrect(c, x0, top, w, h, w / 2); g = cairo.LinearGradient(x0, 0, x0 + w, 0)
            for p, e in ((0, 0.40), (0.14, 0.05), (0.24, 0.42), (0.30, 0.04), (0.85, 0.02), (1, 0.28)):
                g.add_color_stop_rgba(p, 1, 1, 1, e * come)
            c.set_source(g); c.fill_preserve(); c.set_source_rgba(0.85, 0.93, 1.0, 0.55 * come); c.set_line_width(3); c.stroke()
            txt = f"{'-' if num(q.get('value')) < 0 else ''}{show_number(v if k > 0.995 else v * k, q.get('value'))}{'%' if str(q.get('unit', '')).strip() == '%' else ''}"
            metal_text(c, txt, cx, top - 44, min(66, slot * 0.36), come, slot - 14, col); un = str(q.get("unit", "")).strip()
            if un and un != "%":
                T.draw(c, un, cx, top - 4 + 0, 26, SOFT, come, "bold", maxw=slot - 16, outline=0.06, outline_rgb=INK, outline_a=0.6)
            fs, lines = T.fit_lines(str(q.get("label", "")), 34, slot - 16, 2, "bold")
            for r, ln in enumerate(lines[:2]):
                T.draw(c, ln, cx, base + 40 + r * fs * 1.18, fs, WHITE, come, "bold", outline=0.06, outline_rgb=INK, outline_a=0.7)
            x.cue(f"b{i}", "fill", when)
    note = x.get("note") or ("Scale squeezed so all fit" if log else "")
    if note:
        tag(c, note, MID, 1224, ramp(x.lt, x.talk * 0.62, x.talk * 0.62 + 0.3), x.acc2, 32)


def stat(c, x):
    """One big number counting up in front of the real thing."""
    s = str(x.get("stat", default="")).strip(); m = re.search(r"\d[\d,]*\.?\d*", s); kind = guess(x, "caption", "sub", "text"); fs = x.facts(2); k = ramp(x.lt, 0.12, 1.25)
    if m and k < 1:
        s2 = s[:m.start()] + show_number(num(m.group()) * out(k, 3), m.group()) + s[m.end():]
    else:
        s2 = s
    with view(c, x, scenery(x, kind), [(0, 1.25, MID, 780), (0.5, 1.02, MID, 800), (x.dur, 1.10, MID, 800)]):
        put(c, x, kind, MID, FLOOR - 60, 860, 640, 1, dim=0.34, reflect=0.15)
        halo(c, x, cy=700, r=640, a=0.18)
    q = spring(x.lt, 0.5); c.save(); c.translate(MID, 690); c.scale(0.6 + 0.4 * q, 0.6 + 0.4 * q); c.translate(-MID, -690)
    w = min(1000, T.width(s, 190) + 140); panel(c, MID - w / 2, 560, w, 260, min(1, x.lt * 5), 44, x.acc, k=0.60); metal_text(c, s2, MID, 690, 190, 1, w - 100, x.acc, x.lt); c.restore()
    if x.get("sub"):
        a = ramp(x.lt, 0.7, 1.0); sz, ls = T.fit_lines(str(x.get("sub")), 46, 880, 2, "bold")
        for i, ln in enumerate(ls[:2]):
            T.draw(c, ln, MID, 880 + i * sz * 1.25, sz, WHITE, a, "bold", outline=0.07, outline_rgb=INK, outline_a=0.75, shadow=0.05)
    for i, f in enumerate(fs):
        when = x.at(i, len(fs), 0.42, 0.75); chip(c, f, 120, 1050 + i * 100, 840, ramp(x.lt, when, when + 0.4), x.acc2); x.cue(f"f{i}", "tick", when)
    x.cue("count", "count", 0.12, 0.7); x.cue("hit", "impact", 1.2, 0.8)


def myth(c, x, kind=None):
    kind = kind or spoken(x, x.get("node", default=None) or guess(x)); cut = x.seg["sentences"][1] if len(x.seg["sentences"]) > 1 and 0.15 < x.seg["sentences"][1] / x.talk < 0.6 else x.talk * 0.30
    if x.lt < cut:
        with view(c, x, "studio_red", [(0, 1.2, MID, 800), (0.5, 1.0, MID, 800), (cut, 1.05, MID, 800)], punch=0):
            put(c, x, kind, MID, FLOOR - 40, 760, 560, 1, dim=0.50)
        s, ls = T.fit_lines("“" + str(x.get("myth", default="")).strip("\"“”") + "”", 74, 880, 3)
        for i, ln in enumerate(ls):
            T.draw(c, ln, MID, 760 + (i - (len(ls) - 1) / 2) * s * 1.2, s, WHITE, ramp(x.lt, 0.15 + i * 0.1, 0.4 + i * 0.1), outline=0.06, outline_rgb=(0.12, 0, 0.01), outline_a=0.85, shadow=0.06)
        q = ramp(x.lt, 0.55, 0.70)
        if q > 0:
            stamp(c, "MYTH", MID, 1040, RED, lerp(2.4, 1.0, out(q, 3)), q); x.cue("stamp", "stamp", 0.66)
        x.cue("buzz", "buzz", 0.05, 0.6)
        return
    y = X(x.seg, x.lt - cut, x.t, x.short); y.talk, y.dur = x.talk - cut, x.dur - cut; y.frac = min(1, y.lt / y.dur); fs = x.facts(3); n = len(fs); room = 84 * n + 16 * max(0, n - 1)
    with view(c, x, "studio_green", None, punch=0.02):
        halo(c, x, cy=680, a=0.24, rgb=GREEN); put(c, x, kind, MID, FLOOR - room - 40, 820, 740 - room, 1, reflect=0.2)
        q = ramp(y.lt, 0.05, 0.2); stamp(c, "FACT", MID + 290, 500, GREEN, lerp(2.0, 0.62, out(q, 3)), q)
    for i, f in enumerate(fs):
        when = cut + (x.talk - cut) * (0.15 + 0.62 * i / max(1, n)); chip(c, f, 90, FLOOR - room + 54 + i * 100, 900, ramp(x.lt, when, when + 0.4), GREEN, "check"); x.cue(f"f{i}", "tick", when)
    x.cue("fact", "ding", cut + 0.05)
    if y.lt < 0.18:
        c.set_source_rgba(0.85, 1, 0.9, 0.7 * (1 - y.lt / 0.18)); c.paint()


def stamp(c, s, cx, cy, rgb, k, a=1.0):
    """Rubber stamp, a little worn."""
    if a <= 0:
        return
    c.save(); c.translate(cx, cy); c.rotate(-0.13); c.scale(k, k); c.push_group(); w = T.width(s, 128) + 90
    rrect(c, -w / 2, -92, w, 184, 24); c.set_source_rgba(*mix(rgb, INK, 0.60), 0.72); c.fill_preserve(); c.set_source_rgba(*rgb, 1); c.set_line_width(13); c.stroke(); rrect(c, -w / 2 + 17, -75, w - 34, 150, 14); c.set_line_width(4); c.stroke()
    T.draw(c, s, 0, 0, 128, rgb); rnd = random.Random(3); c.set_operator(cairo.OPERATOR_DEST_OUT)
    for _ in range(70):
        c.arc(rnd.uniform(-w / 2, w / 2), rnd.uniform(-95, 95), rnd.uniform(0.8, 3.4), 0, TAU); c.set_source_rgba(0, 0, 0, rnd.uniform(0.3, 0.9)); c.fill()
    c.pop_group_to_source(); c.paint_with_alpha(min(1, a * 1.5)); c.restore()


def binary(c, x):
    """Eight bulbs = one byte."""
    word = str(x.get("word", "text_value")).strip()[:4]; vals = [ord(ch) % 256 for ch in word] if word else [int(num(x.get("number", default=65), 65)) % 256]; n = len(vals)
    k = min(n - 1, int(ramp(x.lt, x.talk * 0.06, x.talk * 0.97) * n)); t0 = x.talk * (0.06 + 0.91 * k / n); v = vals[k]; s = x.lt - t0; per = min(0.28, x.talk * 0.91 / n * 0.55 / 8); total = 0
    with view(c, x, "server" if x.i % 2 == 0 else x.studio, None, bright=0.55, punch=0.0):
        for i in range(8):
            bit = v >> (7 - i) & 1; lit = bit and s > i * per; total += (128 >> i) if lit else 0; cx = 165 + (i % 4) * 250; cy = 655 + (i // 4) * 300; panel(c, cx - 112, cy - 200, 224, 282, 1, 28, YELLOW if lit else None, k=0.55)
            if lit:
                glow(c, cx, cy - 90, 190, (1.0, 0.80, 0.40), 0.75)
            put(c, x, "bulb", cx, cy + 2, 150, 190, 1, dim=0.0 if lit else 0.74, phase=i * 0.1)
            T.draw(c, "1" if lit else "0", cx - 58, cy + 46, 52, YELLOW if lit else (0.55, 0.6, 0.68), 1); T.draw(c, str(128 >> i), cx + 44, cy + 48, 32, SOFT if lit else (0.45, 0.5, 0.58), 1, "bold")
            if bit:
                x.cue(f"k{k}{i}", "click", t0 + i * per, 0.7)
    done = s > 8 * per; panel(c, 120, 1074, 840, 130, 1, 32, x.acc); metal_text(c, f"= {total}" + (f"  =  “{word[k]}”" if word and done else ""), MID, 1140, 84, 1, 780, x.acc if done else None, x.lt)
    if done:
        x.cue(f"d{k}", "ding", t0 + 8 * per)


# ------------------------------------------------------------------ computer scenes
PC_PART = {"cpu": ("cpu", ["The brain of the computer", "Runs every instruction", "Billions of steps a second"]), "ram": ("ram", ["Short-term memory", "Very fast", "Forgets when power is off"]),
           "gpu": ("gpu", ["Draws every pixel", "Thousands of small cores", "Games, video, AI"]), "ssd": ("ssd", ["Keeps your files", "No moving parts"]), "chipset": ("board", ["Traffic police of the board", "Connects USB, storage, network"]),
           "power": ("psu", ["Feeds the whole board", "12 V, 5 V and 3.3 V"]), "vrm": ("board", ["Steps 12 V down to about 1 V", "Clean power for the CPU"]), "io": ("board", ["USB, network, audio, display"]),
           "bios": ("bios", ["First program at power on", "Checks and starts the PC"]), "board": ("board", ["Connects every part", "Copper roads for data and power"])}


def pc_part(c, x):
    kind, facts = PC_PART.get(str(x.get("part")), PC_PART["board"]); object_with_facts(c, x, kind, x.facts() or facts)


def cpu_core(c, x):
    n = int(clamp(num(x.get("cores", default=8), 8), 1, 16)); fs = x.facts() or [f"{x.get('ghz', default='4')} GHz clock", "Each core does its own work", "Cache keeps data close"]; cols = min(4, max(2, math.ceil(math.sqrt(n)))); rows = -(-n // cols)
    with view(c, x, "server", [(0, 1.5, MID, 700), (0.8, 1.0, MID, 800), (x.dur, 1.05, MID, 800)], bright=0.7, punch=0.0):
        put(c, x, "cpu_die", MID, 900, 760, 460, 1, dim=0.25); w, h = 640 / cols, min(150, 420 / rows)
        for i in range(n):
            a = ramp(x.lt, 0.5 + i * 0.06, 0.8 + i * 0.06); busy = 0.5 + 0.5 * math.sin(x.t * 7 + i * 1.9); xx = MID - 320 + (i % cols) * w; yy = 660 - rows * h / 2 + (i // cols) * h
            panel(c, xx + 6, yy + 6, w - 12, h - 12, a, 14, mix(x.acc, x.acc2, busy), mix(INK, x.acc, 0.25 * busy), 0.55); glow(c, xx + w / 2, yy + h / 2, w * 0.6, x.acc, 0.35 * busy * a); T.draw(c, f"CORE {i + 1}", xx + w / 2, yy + h / 2, min(32, w * 0.17), WHITE, a, "bold")
    for i, f in enumerate(fs[:3]):
        when = x.at(i, len(fs), 0.28, 0.8); chip(c, f, 90, 940 + i * 100, 900, ramp(x.lt, when, when + 0.4), x.acc); x.cue(f"f{i}", "tick", when)
    x.cue("in", "zap", 0.4, 0.6)


def clock_wave(c, x):
    ghz = clamp(num(x.get("ghz", default=4), 4), 0.001, 9); k = ramp(x.lt, x.talk * 0.1, x.talk * 0.7); f = lerp(1.2, 22, ease(k)); full = ghz * 1e9
    with view(c, x, "server", None, bright=0.6, punch=0.0):
        put(c, x, "cpu", MID, 1010, 620, 360, 1, dim=0.05); pts = []; ph = x.t * 3
        for i in range(541):
            u = i / 540; lv = 1 if ((u * f - ph) % 1) < 0.5 else 0; q = (-10 + 1100 * u, 600 - lv * 110)
            if pts and pts[-1][1] != q[1]:
                pts.append((q[0], pts[-1][1]))
            pts.append(q)
        beam(c, pts, x.acc, 1, 5); tag(c, "ONE TICK = ONE STEP", MID, 440, ramp(x.lt, 0.4, 0.7), x.acc, 34)
    v = full if k >= 1 else full ** k; panel(c, 70, 1050, 940, 150, 1, 32, x.acc2); metal_text(c, f"{v:,.0f}", MID, 1106, 74, 1, 880, x.acc2, x.lt); T.draw(c, "TICKS EVERY SECOND", MID, 1168, 32, SOFT, 1, "bold"); x.cue("count", "count", x.talk * 0.1); x.cue("hit", "impact", x.talk * 0.7, 0.7)


def storage(c, x):
    m = str(x.get("mode", default="both")).lower()
    if m in ("hdd", "ssd"):
        object_with_facts(c, x, m, x.facts() or (["Spinning magnetic plates", "An arm reads the data"] if m == "hdd" else ["No moving parts", "Electrons in tiny cells"])); return
    x.seg.setdefault("left", {"node": "hdd", "title": "HARD DISK", "facts": ["Spinning plates", "Moving arm", "Slower"]}); x.seg.setdefault("right", {"node": "ssd", "title": "SSD", "facts": ["No moving parts", "Electrons in cells", "Much faster"]}); compare(c, x)


def ram_cells(c, x):
    off_t = x.talk * 0.72; off = x.lt > off_t; rnd = random.Random(2); cols, rows = 8, 5; wv = (x.t * 1.1) % 1.6
    with view(c, x, "studio_red" if off else x.studio, None, bright=0.5 if off else 0.75, punch=0.0):
        put(c, x, "ram", MID, 640, 780, 220, 1, dim=0.5 if off else 0)
        for r in range(rows):
            for q in range(cols):
                b = rnd.random() < 0.55; p = rnd.random(); xx, yy = 120 + q * 105, 690 + r * 88; ref = math.exp(-((r / rows - wv) * 7) ** 2); lv = 0 if off else (0.45 + 0.55 * max(ref, 0.5 + 0.5 * math.sin(x.t * 2.5 + p * 6))) if b else 0.0
                panel(c, xx, yy, 95, 78, 1, 14, CYAN if lv > 0.1 else None, k=0.55); rrect(c, xx + 12, yy + 66 - 50 * lv, 71, 50 * lv, 8); c.set_source_rgba(*mix((0.1, 0.4, 0.8), CYAN, lv), 0.95); c.fill() if lv > 0.02 else c.new_path()
                if lv > 0.5:
                    glow(c, xx + 47, yy + 42, 60, CYAN, 0.30 * lv)
                T.draw(c, "1" if b and not off else "0" if not off else "", xx + 47, yy + 39, 34, WHITE, 0.95)
    if off:
        stamp(c, "POWER OFF", MID, 860, RED, lerp(1.7, 0.80, out(ramp(x.lt, off_t, off_t + 0.15), 3)), ramp(x.lt, off_t, off_t + 0.1)); tag(c, "EVERYTHING IS LOST", MID, 1190, ramp(x.lt, off_t + 0.5, off_t + 0.8), RED, 42, True); x.cue("off", "stamp", off_t + 0.1); x.cue("down", "buzz", off_t)
    elif x.get("sub"):
        tag(c, x.get("sub"), MID, 1190, ramp(x.lt, 0.8, 1.1), x.acc2, 38, True)


def gpu_cores(c, x):
    """The same photo painted by a CPU (dot by dot) and by a GPU (all at once)."""
    pic = S.place("field" if x.i % 2 else "sea"); n = 16; t0, t1 = x.talk * 0.10, x.talk * 0.46
    c.set_source_rgb(0.01, 0.012, 0.02); c.paint(); backdrop(c, x.studio, x.t, bright=0.5)
    for s, (kind, name, sub, col) in enumerate((("cpu", "CPU", "FEW BIG CORES", x.acc2), ("gpu", "GPU", "THOUSANDS OF SMALL CORES", x.acc))):
        y0 = 404 + s * 404; panel(c, 40, y0, 1000, 392, 1, 38, col); put(c, x, kind, 270, y0 + 300, 400, 230, 1); T.draw(c, name, 270, y0 + 52, 60, col); T.draw(c, sub, 270, y0 + 350, 30, SOFT, 1, "bold", maxw=420)
        px, py, pw = 530, y0 + 36, 470; ph = 320; cw, ch = pw / n, ph / (n * 0.66); rows = int(n * 0.66 + 0.5); tot = n * rows; k = ramp(x.lt, t0, x.talk * 1.15) if s == 0 else ramp(x.lt, t1, t1 + 0.35); done = tot * k
        rrect(c, px, py, pw, ph, 16); c.set_source_rgb(0.02, 0.025, 0.035); c.fill(); c.save(); rrect(c, px, py, pw, ph, 16); c.clip()
        if s == 0:
            for q in range(int(done)):
                c.rectangle(px + (q % n) * cw, py + (q // n) * ch, cw + 0.5, ch + 0.5)
        else:
            rnd = random.Random(1)
            for q in range(tot):
                if rnd.random() < k:
                    c.rectangle(px + (q % n) * cw, py + (q // n) * ch, cw + 0.5, ch + 0.5)
        c.clip(); c.translate(px + pw / 2, py + ph * 0.45); c.scale(0.40, 0.40); c.set_source_surface(pic, -620, -950); c.paint(); c.restore()
        if s == 0 and 0 < k < 1:
            q = int(done); glow(c, px + (q % n + 0.5) * cw, py + (q // n + 0.5) * ch, 50, col, 1)
        rrect(c, px, py, pw, ph, 16); c.set_source_rgba(1, 1, 1, 0.35); c.set_line_width(2.5); c.stroke()
    tag(c, "ALL AT ONCE!", 765, 1196, ramp(x.lt, t1 + 0.3, t1 + 0.6), x.acc, 38, True); x.cue("cpu", "count", t0); x.cue("gpu", "zap", t1); x.cue("ding", "ding", t1 + 0.35)


def pc_heat(c, x):
    hi = num(x.get("temp", default=75), 75); t1, t2 = x.talk * 0.42, x.talk * 0.55; up = ease(ramp(x.lt, 0.3, t1)); cool = ease(ramp(x.lt, t2, x.talk * 0.9)); v = lerp(lerp(30, hi, up), max(38, hi * 0.66), cool); h = clamp((v - 30) / 60); col = mix(CYAN, (1.0, 0.28, 0.10), h); fs = x.facts(2)
    with view(c, x, x.studio, None, bright=0.85, punch=0.02):
        halo(c, x, cy=760, r=600, a=0.20 + 0.4 * h, rgb=col); put(c, x, "cooler", MID - 60, 960, 640, 520, 1, rate=0.15 + 2.2 * ramp(x.lt, t2 - 0.2, t2 + 0.6)); glow(c, MID - 60, 850, 300, (1.0, 0.30, 0.08), 0.6 * h)
        rnd = random.Random(8)
        for i in range(16):
            u = (x.t * 0.5 + rnd.random()) % 1; glow(c, MID - 60 + rnd.uniform(-200, 200) + 380 * cool * u, 900 - u * 420, 40 + 50 * u, (1.0, 0.45, 0.15), 0.28 * h * (1 - u))
    panel(c, 760, 470, 260, 130, 1, 30, col); metal_text(c, f"{v:.0f}°C", 890, 536, 76, 1, 230, col); x.cue("up", "riser", 0.3, 0.6); x.cue("fan", "whoosh", t2)
    for i, f in enumerate(fs):
        when = x.at(i, len(fs), 0.35, 0.75); chip(c, f, 90, 1040 + i * 100, 900, ramp(x.lt, when, when + 0.4), x.acc)


def pc_power(c, x):
    with view(c, x, x.studio, None, bright=0.78, punch=0.0):
        a = ramp(x.lt, 0.1, 0.6); pts = [(-20 + 620 * u / 90, 545 - 80 * math.sin(u / 90 * TAU * 3 - x.t * 9)) for u in range(int(90 * a) + 1)]; beam(c, pts, YELLOW, 1, 6); tag(c, "WALL: AC 230 V", 270, 430, a, YELLOW, 34)
        put(c, x, "psu", MID, 900, 520, 340, 1)
        for i, (v, who, col) in enumerate((("12 V", "CPU, GPU", (1.0, 0.45, 0.35)), ("5 V", "USB, DRIVES", YELLOW), ("3.3 V", "SMALL CHIPS", CYAN))):
            when = x.at(i, 3, 0.35, 0.75); k = ramp(x.lt, when, when + 0.5); yy = 985 + i * 82
            if k > 0:
                beam(c, [(330, yy), (330 + 690 * out(k), yy)], col, 0.9, 6)
                for j in range(4):
                    u = (x.t * 0.7 + j / 4) % 1; glow(c, 330 + 690 * u * k, yy, 26, col, 0.9)
                tag(c, v, 180, yy, k, col, 40); T.draw(c, who, 1000, yy - 28, 30, WHITE, k, "bold", "right"); x.cue(f"v{i}", "zap", when, 0.5)
    x.cue("in", "zap", 0.1, 0.6)


# ------------------------------------------------------------------ engine scenes
STROKES = [("INTAKE", (0.30, 0.74, 1.0)), ("COMPRESSION", (0.66, 0.56, 1.0)), ("POWER", (1.0, 0.50, 0.14)), ("EXHAUST", (0.72, 0.78, 0.86))]


def stroke_row(c, act, a=1.0, y=1180):
    for i, (nm, col) in enumerate(STROKES):
        on = i == act; w = 232; xx = 60 + i * 243; panel(c, xx, y - 34, w, 68, a, 20, col if on else None, k=0.85 if on else 0.5); T.draw(c, nm, xx + w / 2, y, 29, col if on else SOFT, a * (1 if on else 0.6), "bold", maxw=w - 26)


def engine_view(c, x, kind, labels=(), place="garage", index=None, rate=1.0, foot=FLOOR, h=740, w=1000, extra=None, cam=None, cx=MID):
    beside = bool(labels) and tall(kind)
    if beside:
        whens = [x.at(i, len(labels), 0.22, 0.78) for i in range(len(labels))]; cx = lerp(cx, 300, ease(ramp(x.lt, whens[0] - 0.4, whens[0] + 0.2)))
    with view(c, x, place, cam or [(0, 1.22, MID, 800), (0.6, 1.0, MID, 800), (x.dur, 1.08, MID, 800)], bright=0.85):
        halo(c, x, cx, a=0.16); put(c, x, kind, cx, foot, w, h, min(1, x.lt * 8 + 0.2), index=index, rate=rate, reflect=0.15)
        if extra:
            extra()
    if beside:
        cards(c, x, list(labels), whens, x.acc); return
    n = len(labels); room = 100 * n
    for i, f in enumerate(labels):
        when = x.at(i, n, 0.22, 0.78); chip(c, f, 90, FLOOR + 40 - room + 50 + i * 100, 900, ramp(x.lt, when, when + 0.4), x.acc); x.cue(f"f{i}", "tick", when)


def e_hook(c, x):
    kind = guess(x, "caption", "sub") if not S.exact("bike") else "bike"
    with view(c, x, "road" if x.t < 1e9 else "garage", [(0, 1.45, MID, 900), (0.55, 1.0, MID, 800), (x.dur, 1.12, MID, 815)]):
        halo(c, x, a=0.18, rgb=ORANGE); put(c, x, kind, MID + 3 * math.sin(x.t * 31) * (1 - x.frac), FLOOR, 960, 620, 1, reflect=0.1)
    r = 1200 + 6400 * ease(ramp(x.lt, 0.2, x.talk * 0.8)); dial(c, 176, 520, 98, 0, 12, r / 1000, "x1000", "RPM", ORANGE, 0.75, x.t, ramp(x.lt, 0.4, 0.7)); x.cue("hit", "impact", 0); x.cue("rev", "rev", 0.15, 0.8)
    if x.get("sub"):
        tag(c, x.get("sub"), MID, 452, ramp(x.lt, 0.75, 1.0), x.acc, 36, True)


def e_intro(c, x):
    fs = [f for f in (x.seg.get("facts") or []) if isinstance(f, (list, tuple)) and len(f) >= 2][:4]; n = len(fs); room = 128 if n else 0

    engine_view(c, x, "eng_run", foot=FLOOR - room, h=740 - room)
    for i, (a_, b) in enumerate([f[:2] for f in fs]):
        when = x.at(i, n, 0.2, 0.75); a = ramp(x.lt, when, when + 0.35); w = 950 / n; xx = 65 + i * w; panel(c, xx + 6, 1060, w - 12, 140, a, 26, x.acc); metal_text(c, str(a_), xx + w / 2, 1112, 62, a, w - 40, x.acc); T.draw(c, str(b), xx + w / 2, 1168, 27, SOFT, a, "bold", maxw=w - 34); x.cue(f"f{i}", "pop", when)


ENG_PART = {"cylinder": "eng_run", "piston": "eng_piston", "crank": "eng_crankshaft", "valves": "eng_valves", "plug": "eng_spark"}


def e_part(c, x):
    object_with_facts(c, x, ENG_PART.get(str(x.get("part")), "eng_run"), x.facts(), "garage" if x.i % 2 else "studio_steel")


def e_cycle(c, x):
    k = S.clip("eng_run"); idx = k.index(x.t, 0.7) if k else 0; act = int(idx / max(1, k.n) * 4) % 4 if k else 0
    engine_view(c, x, "eng_run", index=idx, foot=FLOOR - 90, h=660); stroke_row(c, act)


def e_stroke(name, which):
    def draw(c, x):
        k = S.clip(name); rep = max(1, round(x.dur / 3.6)); u = (x.lt / x.dur * rep) % 1; idx = int(min(k.n - 1, u * k.n)) if k and not k.loop else None; fs = x.facts(2)
        whens = [x.at(i, len(fs), 0.2, 0.7) for i in range(len(fs))]; side = ease(ramp(x.lt, whens[0] - 0.4, whens[0] + 0.2)) if fs else 0
        engine_view(c, x, name, index=idx, foot=FLOOR - 72, h=690, cx=lerp(MID, 300, side)); stroke_row(c, which); cards(c, x, fs, whens, STROKES[which][1], mid=770)
        for i, w in enumerate(whens):
            x.cue(f"f{i}", "tick", w)
        for j in range(rep):
            x.cue(f"s{j}", ("suck", "whoosh", "bang", "exhaust")[which], j * x.dur / rep + (0.1 if which != 2 else 0.12), 0.8)
        if which == 2 and u < 0.10:
            glow(c, MID, 620, 700, (1.0, 0.6, 0.2), 0.8 * (1 - u / 0.10))
    return draw


def e_stat(c, x):
    v = str(x.get("stat_visual", default="plain"))
    if v == "air_fuel":
        with view(c, x, x.studio, None, bright=0.8, punch=0.0):
            rnd = random.Random(1)
            for i in range(15):
                when = 0.3 + i * min(0.12, x.talk * 0.4 / 15); k = spring(x.since(when), 0.4)
                if k > 0:
                    draw_ball(c, 150 + (i % 5) * 130, 560 + (i // 5) * 130, 56 * k, (0.42, 0.76, 1.0)); T.draw(c, "AIR", 150 + (i % 5) * 130, 560 + (i // 5) * 130, 26 * k, WHITE, 0.9, "bold"); x.cue(f"a{i}", "tick", when, 0.4)
            k = spring(x.since(x.talk * 0.5), 0.5)
            if k > 0:
                glow(c, 890, 700, 200, ORANGE, 0.6); draw_ball(c, 890, 700, 72 * k, (1.0, 0.60, 0.10)); T.draw(c, "PETROL", 890, 700, 25 * k, INK, 1, "bold"); x.cue("p", "pop", x.talk * 0.5)
        metal_text(c, str(x.get("stat")), MID, 1010, 150, ramp(x.lt, x.talk * 0.55, x.talk * 0.6), 900, x.acc, x.lt); T.draw(c, str(x.get("sub")), MID, 1130, 44, WHITE, ramp(x.lt, x.talk * 0.6, x.talk * 0.66), "bold", maxw=900, outline=0.06, outline_rgb=INK, outline_a=0.7); return
    if v == "compression":
        engine_view(c, x, "eng_compression", foot=FLOOR - 190, h=560); a = ramp(x.lt, 0.3, 0.6); panel(c, 90, 1010, 900, 180, a, 36, x.acc); metal_text(c, str(x.get("stat")), MID, 1078, 110, a, 820, x.acc, x.lt); T.draw(c, str(x.get("sub")), MID, 1156, 36, SOFT, a, "bold", maxw=820); x.cue("hit", "impact", 0.4, 0.6); return
    stat(c, x)


def e_camshaft(c, x):
    turns = x.lt * 1.1; engine_view(c, x, "eng_valves", foot=FLOOR - 190, h=560)
    for j, (nm, v, col) in enumerate((("CRANKSHAFT", turns * 2, x.acc2), ("CAMSHAFT", turns, x.acc))):
        a = out(ramp(x.lt, 0.4 + j * 0.3, 0.8 + j * 0.3)); xx = 60 + j * 490; panel(c, xx, 1010, 470, 176, a, 26, col); T.draw(c, nm, xx + 235, 1048, 34, col, a, "bold"); metal_text(c, f"{v:.1f}", xx + 160, 1124, 78, a, 220); T.draw(c, "TURNS", xx + 345, 1124, 32, SOFT, a, "bold")


def e_crank(c, x):
    ks = ["eng_crank", "eng_gearbox", "eng_chain"]; ks = [k for k in ks if S.exact(k)] or ["eng_run"]; n = len(ks); i = min(n - 1, int(x.lt / x.dur * n)); y = X(x.seg, x.lt - i * x.dur / n, x.t, x.short); y.dur = x.dur / n; names = {"eng_crank": "PISTON → CRANKSHAFT", "eng_gearbox": "CLUTCH → GEARBOX", "eng_chain": "CHAIN → REAR WHEEL", "eng_run": "PISTON → CRANKSHAFT"}
    engine_view(c, y, ks[i], foot=FLOOR - 80, h=650); tag(c, names[ks[i]], MID, 1172, ramp(y.lt, 0.1, 0.4), x.acc, 44, True)
    for j in range(n):
        x.cue(f"k{j}", "whoosh", j * x.dur / n, 0.7)


def e_throttle(c, x):
    u = ease(ramp(x.lt, x.talk * 0.12, x.talk * 0.62))
    if re.search(r"shut|clos|release|மூடு|மூடி|விடும்|விட்ட", f"{x.get('caption')} {x.get('text')}".lower()) and not re.search(r"open|திற", str(x.get("caption")).lower()):
        u = 1 - u                       # the rider lets go
    k = S.clip("eng_throttle"); engine_view(c, x, "eng_throttle", index=int(u * (k.n - 1)) if k and not k.loop else None, foot=930, h=510, w=940); dial(c, 270, 1075, 128, 0, 12, 1.3 + 7.2 * u, "x1000", "RPM", ORANGE, 0.75, x.t); panel(c, 450, 1000, 540, 150, 1, 30, x.acc); metal_text(c, f"{u * 100:.0f}%", 580, 1076, 90, 1, 220, x.acc); T.draw(c, "THROTTLE OPEN", 840, 1076, 32, SOFT, 1, "bold", maxw=270); x.cue("rev", "rev", x.talk * 0.12)


def e_cooling(c, x):
    cool = ease(ramp(x.lt, x.talk * 0.42, x.talk * 0.85)); v = lerp(lerp(60, 128, ease(ramp(x.lt, 0.2, x.talk * 0.4))), 92, cool); h = clamp((v - 60) / 70); col = mix((0.35, 0.8, 1.0), (1.0, 0.30, 0.10), h)

    def air():
        a = ramp(x.lt, x.talk * 0.40, x.talk * 0.5); rnd = random.Random(3)
        for i in range(12):
            yy = 520 + i * 48; pts = [(-60 + 1200 * u / 40, yy + 16 * math.sin(u * 0.35 + x.t * 5 + i)) for u in range(41)]; s = (x.t * 1.3 + rnd.random()) % 1; q = int(s * 52) - 6; beam(c, pts[max(0, q - 9):max(0, q)], mix((0.5, 0.9, 1.0), (1.0, 0.5, 0.2), clamp(s * 1.3 - 0.3) * h), 0.7 * a, 4)
    engine_view(c, x, "eng_hot", foot=FLOOR - 60, h=690, extra=air); panel(c, 740, 450, 280, 130, 1, 30, col); metal_text(c, f"{v:.0f}°C", 880, 516, 76, 1, 250, col); x.cue("up", "riser", 0.2, 0.6); x.cue("air", "whoosh", x.talk * 0.42)


def e_tips(c, x):
    ic = {"oil": "eng_oil", "filter": "eng_filter_clean", "clock": "clock", "warn": "eng_hot", "wrench": "gear"}; chain(c, x, [(ic.get(str(t[0]), "gear"), str(t[1])) for t in (x.seg.get("tips") or []) if isinstance(t, (list, tuple)) and len(t) > 1][:3] or [("gear", "")], True)


def e_tip(c, x):
    i = str(x.get("icon")); kind = {"oil": "eng_oil", "filter": "eng_filter_dirty", "clock": "eng_run"}.get(i) or (guess(x, "caption", "text") if S.exact(guess(x, "caption", "text")) else "eng_run"); warn = i == "warn"
    if x.short["hero"] == kind == "bike":
        kind = "eng_run"
    object_with_facts(c, x, kind, x.facts(), "studio_amber" if warn else "garage", "check", YELLOW if warn else GREEN, "warn" if warn else None)


def e_myth(c, x):
    if str(x.get("myth_visual")) == "knock":
        x.seg.setdefault("facts", [str(v) for v in (x.seg.get("causes") or [])][:2] + ([str(x.get("action"))] if x.get("action") else [])); myth(c, x, "eng_knock"); return
    myth(c, x, "eng_run")


def e_history(c, x):
    engine_view(c, x, "eng_flywheel" if x.frac < 0.55 else "eng_run", foot=FLOOR - 200, h=540); a = 1 if x.frac < 0.55 else 0
    if a:
        c.set_operator(cairo.OPERATOR_HSL_SATURATION); c.set_source_rgba(0.5, 0.5, 0.5, 1); c.paint(); c.set_operator(cairo.OPERATOR_OVER); c.set_source_rgba(0.55, 0.36, 0.12, 0.20); c.paint()
    panel(c, 90, 990, 900, 200, 1, 34, x.acc); metal_text(c, str(x.get("year")) if a else "TODAY", MID, 1056, 104, 1, 820, x.acc, x.lt); T.draw(c, " ".join(str(v) for v in (x.get("who"), x.get("where")) if v) if a else " • ".join(map(str, x.seg.get("today") or [])), MID, 1146, 38, WHITE, 1, "bold", maxw=840); x.cue("in", "whoosh", 0); x.cue("now", "impact", x.dur * 0.55, 0.6)


def simple(kind, *labels):
    return lambda c, x: engine_view(c, x, kind, x.facts(2) or list(labels))


COMMON = {"hook": hook, "part": part, "flow": flow, "steps": steps, "recap": steps, "cycle": cycle, "compare": compare, "wave": wave, "orbit": orbit, "gears": gears, "forces": forces, "layers": layers, "circuit": circuit,
          "particles": particles, "gauge": gauge, "timeline": timeline, "bars": bars, "stat": stat, "tip": tip, "myth": myth, "binary": binary, "outro": stat}
SCENES = {"world": COMMON,
          "pc": {**COMMON, "part": pc_part, "cpu_core": cpu_core, "clock": clock_wave, "storage": storage, "ram_cells": ram_cells, "gpu_cores": gpu_cores, "heat": pc_heat, "power": pc_power},
          "engine": {**COMMON, "hook": e_hook, "intro": e_intro, "part": e_part, "cycle_title": e_cycle, "intake": e_stroke("eng_intake", 0), "compression": e_stroke("eng_compression", 1), "power": e_stroke("eng_power", 2),
                     "exhaust": e_stroke("eng_exhaust", 3), "stat": e_stat, "history": e_history, "flywheel": simple("eng_flywheel", "STORES THE ENERGY", "MOVES THE OTHER 3 STROKES"), "camshaft": e_camshaft, "crank": e_crank,
                     "throttle": e_throttle, "cooling": e_cooling, "tips_title": e_tips, "tip": e_tip, "myth": e_myth, "outro_recap": e_cycle}}


def draw(c, x):
    SCENES.get(x.fmt, COMMON).get(x.seg["scene"], stat)(c, x)
