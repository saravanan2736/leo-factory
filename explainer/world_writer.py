"""Gemini writes a general "how it works" script (Tanglish narration) using only scenes world.py can draw.
Any subject: science, space, vehicles, money, phones, the home, the body, nature, everyday "why" questions.

    python world_writer.py "<topic>" "<angle / notes>" <out_script.json>
"""
import json
import re
import sys
from pathlib import Path

import pc_writer
import tts_gemini as tg
import writer

# the realistic 3D objects in the library (props3d/); every name here has its own clip
OBJECTS = """
space and weather: sun, moon, earth, earth_cut (layers inside the earth), planet, star, rocket, satellite, cloud, cloud_rain, rain, lightning, snow, wind, ice
nature: tree, plant, leaf, mountain, volcano, ocean, water (glass filled from a tap), drop, tap, fire, ground (soil layers), crystal, seed_salt (spoon of salt)
vehicles and road: car, ev, bike, scooter, bicycle, auto, bus, truck, train, ship, plane, helicopter, fuel (petrol pump), engine (motorcycle engine), brake, wheel, tyre_cut, gear, gear_shift, road, helmet
home: fridge, ac (indoor unit), ac_out (outdoor unit), fan, microwave, cooker (pressure cooker), gas_stove, mixer, purifier, food, tv, radio, speaker, remote, clock, lamp, lock, key, house, thermometer
electricity: bulb, led, switch, plug, charger, battery, battery_full (car battery), battery_cut (inside a cell), motor, solar, turbine, pylon, transformer, factory, magnet, pipe
phones, internet, computers: phone, app, screen (laptop), keyboard, monitor, camera, printer, router, wifi, internet, server, tower (mobile tower), gps, fiber, ethernet, cpu, ram, ssd, gpu, usb
money: phone_pay (payment done on a phone), coin, cash, card, card_chip, atm, bank, qr, shop
body and health: user (a person), heart, blood, brain, eye, eye_cut, ear, ear_cut, lungs, bone, sweat (inside the skin), cell, dna, virus, antibody, pill, syringe
science and other: atom, molecule (water), balls (gas molecules), scale, stopwatch, gauge_meter (pressure gauge), magnifier, book, calendar, gift, trophy, warning_light, stairs, tool_wrench, pin
"""
ICONS = "\n" + OBJECTS.strip()
_OLD = ("bolt, battery_full, wifi, road, food, factory")          # names older scripts used


SCENES = f"""
hook       Ring of floating drawings about the topic, big title over it. Fields: caption (the hook, max 40 chars),
           sub (short English line), nodes (4-7 drawings from the list that fit the topic).
part       One drawing big + info card with title and facts. Fields: node, title, facts (2-4 short lines).
flow       2-5 things in a row with packets flowing from one to the next (money, signals, water, power, food...).
           Fields: nodes (2-5 drawings), labels (same count, short UPPERCASE), sub (one line).
cycle      3-6 steps around a loop with a glowing dot going round (water cycle, fridge gas loop, seasons, 4-stroke).
           Fields: steps (list of {{"node", "label"}}), center (short line in the middle), sub.
compare    Two cards side by side with VS and facts popping in turn. Fields: left and right (each {{"node", "title",
           "facts": [2-4 short lines]}}), verdict (optional one line).
wave       1-3 animated waves in lanes, labelled (sound, light, radio, WiFi, AC, earthquake...). Fields: waves (list of
           {{"label", "freq" (1-8, relative: higher = more waves), "amp" (0.2-1)}}), sub. With 1 wave a "1 WAVELENGTH"
           marker shows.
orbit      A body in the middle with 1-3 things going round it on orbits (moon, satellites, planets, electrons).
           Fields: center (drawing), center_label, bodies (list of {{"node", "label", "speed" (0.2-2)}}), sub.
gears      2-3 meshing gears turning: small gear fast, big gear slow. Fields: teeth (list of 2-3 numbers 8-60),
           labels (same count, short), sub.
forces     One drawing in the middle with labelled force arrows growing from it (lift/weight/thrust/drag, friction,
           buoyancy, gravity). Fields: node, forces (list of 1-4 {{"dir": up|down|left|right, "label", "size" (0.3-1)}}),
           motion (left, right, up, float or none), sub.
layers     2-6 stacked bands top to bottom with labels and notes (sky layers, inside the earth, skin, road, screen).
           Fields: layers (list of {{"label", "note"}} from TOP to BOTTOM).
circuit    Power source, switch and a load in a loop: the switch closes, electrons flow, the load comes alive.
           Fields: source (battery, plug or solar), source_label, load (bulb, fan, motor, speaker, phone...),
           load_label, sub.
particles  Molecules in boxes. mode "heat": they speed up as it heats (fields: from, to in °C, labels: [1 line]);
           mode "states": solid / liquid / gas side by side; mode "pressure": a piston squeezes them (field: note).
gauge      A dial whose needle sweeps to a value. Fields: value, min, max, unit, label, sub. Only TRUE numbers.
timeline   2-6 dated points along a line. Fields: points (list of {{"year", "label"}}), sub. Only TRUE dates.
bars       2-5 animated bars with numbers counting up. Fields: items (list of {{"label", "value" (number), "unit"}}),
           note (optional). Only TRUE, typical numbers.
stat       A big number card. Fields: stat (e.g. "300,000 km/s"), sub (what it means), facts (0-3 lines).
steps      2-4 numbered cards, each a drawing + one line (how-to, the stages of something). Fields: items (list of
           [node, "short line"]).
tip        One piece of advice: a drawing + warning/wrench icon + info card. Fields: node, icon (warn or wrench),
           title, facts (2-3 lines).
myth       MYTH stamp + quote, then FACT with a drawing and facts. Fields: myth (the wrong belief, short),
           fact_caption, node, facts (2-3 lines).
recap      3-4 cards, each a drawing + one line. Fields: items (list of [node, "short line"]).
outro      End card: subscribe + comment prompt + 4 next-topic chips. Fields: caption, next (4 UPPERCASE topics,
           each at most 14 characters).

Drawings ("node"/"nodes"/"center"/"source"/"load") are realistic 3D objects. Use only these names, and ALWAYS the one the
narration is talking about at that moment (a video about pressure cookers shows the cooker, never a random object):{ICONS}
"""

RULES = pc_writer.RULES.replace(
    "This series: computers and their parts (CPU, RAM, storage, GPU, power, cooling, how data moves).",
    "This series: how everyday things, science, space, vehicles, money, the body and nature really work.").replace(
    "only state facts that are true for typical home computers today", "only state facts that are true").replace(
    "(CPU, RAM, GHz, SSD...)", "(gravity, satellite, battery, km/h...)").replace(
    "(phone, laptop, games, UPI\napps, power cuts)", "(Chennai heat, monsoon, auto, train, UPI, cricket,\nmobile, "
    "pressure cooker, power cuts)").replace('"How a CPU works"', '"How GPS works"')

VALID = {"hook", "part", "flow", "cycle", "compare", "wave", "orbit", "gears", "forces", "layers", "circuit",
         "particles", "gauge", "timeline", "bars", "stat", "steps", "tip", "myth", "recap", "outro"}
ICON_SET = {n for line in (OBJECTS.strip().splitlines()) for n in re.findall(r"[a-z_]+", re.sub(r"\([^)]*\)", "", line.split(":", 1)[1]))} | set(_OLD.split(", "))


def repair(s):
    """Backup models sometimes put the scene name under another key."""
    for x in s.get("segments") or []:
        if isinstance(x, dict) and x.get("scene") not in VALID:
            for k in ("layout", "type", "kind", "scene_type", "template", "scene"):
                v = str(x.get(k, "")).strip().lower()
                if v in VALID:
                    x["scene"] = v
                    break
    return s


def _num(v):
    try:
        float(str(v).replace(",", ""))
        return True
    except (TypeError, ValueError):
        return False


def problems(s):
    out = []
    segs = s.get("segments") or []
    if not 16 <= len(segs) <= 30:
        out.append(f"has {len(segs)} segments (want 18-26)")
    total = sum(len(x.get("text", "")) for x in segs)
    if not 3600 <= total <= 6500:
        out.append(f"narration is {total} characters (want 4200-5500)")
    ids = [x.get("id") for x in segs]
    if len(set(ids)) != len(ids):
        out.append("segment ids are not unique")
    icon = lambda v: str(v or "").strip().lower() in ICON_SET   # noqa: E731
    for x in segs:
        sid, sc = x.get("id"), x.get("scene")
        if sc not in VALID:
            out.append(f"{sid}: unknown scene {sc!r} (must be one of {sorted(VALID)})")
        if not x.get("text") or not x.get("caption"):
            out.append(f"{sid}: needs text and caption")
        if re.search(r"[\[\]{}*#_]|\(.*\)", x.get("text", "")):
            out.append(f"{sid}: narration has brackets/markup that would be read aloud")
        if not re.search(r"[஀-௿]", x.get("text", "")):
            out.append(f"{sid}: narration must be Tamil script (Tanglish)")
        if len(x.get("caption", "")) > 40:
            out.append(f"{sid}: caption too long")
        if sc in ("part", "tip", "myth", "forces") and not icon(x.get("node")):
            out.append(f"{sid}: node must be a drawing from the list")
        if sc == "flow" and not (2 <= len(x.get("nodes") or []) <= 5 and all(icon(n) for n in x["nodes"])):
            out.append(f"{sid}: flow needs 2-5 nodes from the drawing list")
        if sc == "cycle":
            st = x.get("steps") or []
            if not (3 <= len(st) <= 6 and all(isinstance(i, dict) and icon(i.get("node")) and i.get("label") for i in st)):
                out.append(f"{sid}: cycle needs 3-6 steps with a drawing node and a label")
        if sc == "compare":
            for side in ("left", "right"):
                v = x.get(side)
                if not (isinstance(v, dict) and icon(v.get("node")) and v.get("title") and v.get("facts")):
                    out.append(f"{sid}: compare needs {side} with node, title and facts")
        if sc == "wave" and not (1 <= len(x.get("waves") or []) <= 3 and
                                 all(isinstance(w, dict) and w.get("label") and _num(w.get("freq", 2)) for w in x["waves"])):
            out.append(f"{sid}: wave needs 1-3 waves with label and freq")
        if sc == "orbit" and not (icon(x.get("center")) and 1 <= len(x.get("bodies") or []) <= 3 and
                                  all(isinstance(b, dict) and icon(b.get("node")) for b in x["bodies"])):
            out.append(f"{sid}: orbit needs a center drawing and 1-3 bodies with drawing nodes")
        if sc == "gears" and not (2 <= len(x.get("teeth") or []) <= 3 and all(_num(v) for v in x["teeth"])):
            out.append(f"{sid}: gears needs 2-3 tooth counts")
        if sc == "forces":
            fs = x.get("forces") or []
            if not (1 <= len(fs) <= 4 and all(isinstance(f, dict) and f.get("dir") in ("up", "down", "left", "right")
                                              and f.get("label") for f in fs)):
                out.append(f"{sid}: forces needs 1-4 forces with dir (up/down/left/right) and label")
        if sc == "layers" and not (2 <= len(x.get("layers") or []) <= 6 and
                                   all(isinstance(i, dict) and i.get("label") for i in x["layers"])):
            out.append(f"{sid}: layers needs 2-6 layers with label")
        if sc == "circuit" and not icon(x.get("load")):
            out.append(f"{sid}: circuit needs a load drawing")
        if sc == "particles" and x.get("mode") not in ("heat", "states", "pressure"):
            out.append(f"{sid}: particles mode must be heat, states or pressure")
        if sc == "gauge" and not (_num(x.get("value")) and _num(x.get("max", 100))):
            out.append(f"{sid}: gauge needs numeric value and max")
        if sc == "timeline" and not (2 <= len(x.get("points") or []) <= 6 and
                                     all(isinstance(p, dict) and p.get("year") for p in x["points"])):
            out.append(f"{sid}: timeline needs 2-6 points with year and label")
        if sc == "bars":
            items = x.get("items") or []
            if not (2 <= len(items) <= 5 and all(isinstance(i, dict) and i.get("label") and _num(i.get("value"))
                                                 for i in items)):
                out.append(f"{sid}: bars needs 2-5 items with label and a numeric value")
        if sc == "stat" and not x.get("stat"):
            out.append(f"{sid}: stat needs the number")
        if sc == "myth" and not x.get("myth"):
            out.append(f"{sid}: myth needs the myth text")
        if sc in ("recap", "steps") and not (2 <= len(x.get("items") or []) <= 4):
            out.append(f"{sid}: {sc} needs 2-4 items [node, line]")
    if segs and segs[0].get("scene") != "hook":
        out.append("first segment must be the hook")
    if segs and segs[-1].get("scene") != "outro":
        out.append("last segment must be the outro")
    if len({x.get("scene") for x in segs}) < 7:
        out.append("use at least 7 different scenes")
    for a, b, c_ in zip(segs, segs[1:], segs[2:]):
        if a.get("scene") == b.get("scene") == c_.get("scene"):
            out.append(f"{c_.get('id')}: same scene 3 times in a row")
    pos = {i: k for k, i in enumerate(ids)}
    for sh in s.get("shorts") or []:
        ks = [pos.get(i) for i in sh.get("segments", [])]
        if not ks or None in ks or ks != list(range(ks[0], ks[0] + len(ks))):
            out.append(f"short {sh.get('name')!r}: segments must be existing, consecutive ids")
            continue
        secs = sum(len(segs[k]["text"]) for k in ks) / 15
        if not 15 <= secs <= 70:
            out.append(f"short {sh.get('name')!r}: about {secs:.0f}s (want 20-55)")
        if any(segs[k].get("scene") == "outro" for k in ks):
            out.append(f"short {sh.get('name')!r}: must not include the outro")
    if not (s.get("shorts") and s.get("title") and s.get("description")):
        out.append("needs title, description and shorts")
    return out


REVIEW = pc_writer.REVIEW.split("SCENE CATALOGUE:")[0].replace("about computers", "about how things work") + \
    "SCENE CATALOGUE:\n" + SCENES


def review(s):
    body = {"contents": [{"parts": [{"text": REVIEW + "\nSCRIPT:\n" + json.dumps(s, ensure_ascii=False)}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0}}
    res = tg.ask(body)
    txt = "".join(p.get("text", "") for p in res["candidates"][0]["content"]["parts"])
    try:
        out = json.loads(txt)
        return [str(x) for x in out] if isinstance(out, list) else []
    except json.JSONDecodeError:
        return []


def write(topic, angle="", note="", tries=4):
    prompt = (RULES + "\nSCENE CATALOGUE:\n" + SCENES +
              f"\n\nNOW WRITE THE SCRIPT FOR THIS TOPIC: {topic}\n" + (f"Angle / notes: {angle}\n" if angle else "") +
              (f"The previous version was rejected by the channel owner. Their note: {note}\n" if note else ""))
    feedback, bad = "", []
    for attempt in range(tries):
        body = {"contents": [{"parts": [{"text": prompt + feedback}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.8}}
        res = tg.ask(body)
        txt = "".join(p.get("text", "") for p in res["candidates"][0]["content"]["parts"])
        try:
            s = json.loads(txt)
        except json.JSONDecodeError as e:
            feedback = f"\n\nYour last reply was not valid JSON ({e}). Reply with only the JSON object."
            continue
        bad = problems(repair(s))
        if not bad:
            bad = review(s)
            if bad and attempt == tries - 1:
                s["review_notes"] = bad
                bad = []
        print(f"writer attempt {attempt + 1}: {len(s.get('segments', []))} segments, problems: {bad or 'none'}")
        if not bad:
            s.setdefault("voice_speed", 1.0)
            s["format"] = "world"
            return s
        feedback = "\n\nYour last script had these problems, fix them all:\n- " + "\n- ".join(bad) + \
                   "\n\nYour last script was:\n" + txt
    raise RuntimeError("script still has problems: " + "; ".join(bad))


to_markdown = writer.to_markdown

if __name__ == "__main__":
    script = write(*sys.argv[1:3])
    Path(sys.argv[3]).write_text(json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", sys.argv[3])
