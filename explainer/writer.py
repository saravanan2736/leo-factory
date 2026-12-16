"""Gemini writes a new explainer script (Tanglish narration) that only uses scenes the renderer can draw.

    python writer.py "<topic>" "<angle / notes>" <out_script.json>
"""
import json
import re
import sys
from pathlib import Path

import tts_gemini as tg

HERE = Path(__file__).parent
EXAMPLE = HERE / "long_4stroke" / "script.json"

# What every scene shows, and the fields it needs. Keep in step with engine_long.py.
SCENES = """
hook         Speeding bike + rev counter, engine flashing. Fields: caption, sub (short English line).
intro        Camera zooms from the bike into the engine cutaway; info card. Fields: caption, facts (4 pairs [BIG, small], e.g. ["1","cylinder"]).
part         Engine cutaway with ONE part lit up + info card. Fields: part (one of: cylinder, piston, crank, valves, plug), caption, title, facts (2-3 short English lines).
cycle_title  Engine running slowly, arrow showing one stroke (top to bottom), 720° cycle dial. Fields: caption.
intake / compression / power / exhaust
             That stroke animated with close-ups, labels, cycle dial. Fields: caption, facts (3 short lines).
stat         A big number card. Fields: stat (e.g. "14.7 : 1", "≈ 10 : 1", "2000°C"), caption, stat_visual
             ("air_fuel" = 15 air blocks vs 1 petrol drop, ONLY for the air-fuel ratio; "compression" = full vs
             squeezed cylinder, ONLY for compression ratio; "plain" = big number + sub + facts), sub, facts.
history      Sepia 'old photo' of an 1870s stationary engine, then today's engine. Fields: caption, year, who, where,
             note, name, today (2 short lines). Only for real, well-known history.
flywheel     Question card ("only 1 of 4 strokes gives power"), then the flywheel storing energy. Fields: caption.
camshaft     Overhead cams + timing chain, crank vs cam turn counters (2:1). Fields: caption.
crank        Crankshaft → chain → rear wheel, with a crank→clutch→gearbox→chain→wheel list. Fields: caption.
throttle     Throttle grip twisting, throttle valve opening, rev counter climbing. Fields: caption.
cooling      Heat map of the engine, air carrying heat off the fins, thermometer, then radiator. Fields: caption.
tips_title   Three tip cards. Fields: caption, tips (3 items [icon, TITLE, sub]; icon one of oil, filter, clock, warn, wrench).
tip          One tip. Fields: caption, icon, facts (2-3 lines). icon "oil" = oil film stopping friction sparks;
             "filter" = clean vs choked air filter; "clock" = cold engine warming up with a 30 s timer;
             "warn" / "wrench" = engine + icon + facts (use for any other advice).
myth         MYTH stamp + quote, then FACT. Fields: caption, myth (the wrong belief, short), fact_caption,
             myth_visual ("knock" = second uncontrolled flame + pressure spikes + piston damage, ONLY for knocking;
             "plain" = engine + facts), facts (for plain) or causes (for knock), action (short advice).
outro_recap  The 4 strokes side by side. Fields: caption, sub (one summary line).
outro        End card: subscribe + comment prompt + 4 next-topic chips. Fields: caption, next (4 UPPERCASE topics).
"""

RULES = """
You write scripts for the YouTube channel "Scarf and Bolts" (how machines really work), for Tamil viewers.

Narration ("text"): spoken Tanglish = Tamil in Tamil script, with English technical words in English letters
(engine, piston, spark plug, RPM...). Friendly, clear, energetic, like explaining to a friend. Numbers as digits.
No emojis, no stage directions, nothing in brackets: every character is read aloud by a voice.
On-screen text (caption, title, facts, sub...): short ENGLISH, captions in UPPERCASE, max ~28 characters.

Accuracy matters more than drama: only state facts that are true for typical petrol bike engines. No made-up
statistics. If unsure, say it more generally.

Structure: 22-28 segments, about 4.5 to 6 minutes when read (around 4500-5500 characters of narration in total;
each segment 80-350 characters). Start with a strong hook question or surprising fact, end with recap + outro.
Every segment's scene must SHOW what its narration says (choose scenes from the catalogue below only).
Segment ids: short snake_case, unique.

Also give:
- "title": YouTube title, Tanglish or English, under 70 characters.
- "short_title": the plain topic in English (e.g. "Why engines knock").
- "description": 2-4 lines for YouTube, plus 5-8 hashtags at the end.
- "tags": 8-15 tags.
- "shorts": 2-3 Shorts cut from the video, each {"name": ..., "segments": [ids of CONSECUTIVE segments]}, each
  20-55 seconds of narration (about 15 characters per second), starting with a segment that hooks on its own.

Reply with only the JSON object: {"title", "short_title", "topic", "description", "tags", "shorts", "segments": [...]}.
Each segment: {"id", "scene", "caption", "text", ...scene fields}.
"""

VALID_SCENES = {"hook", "intro", "part", "cycle_title", "intake", "compression", "power", "exhaust", "stat",
                "history", "flywheel", "camshaft", "crank", "throttle", "cooling", "tips_title", "tip", "myth",
                "outro_recap", "outro"}
PARTS = {"cylinder", "piston", "crank", "valves", "plug"}
ICONS = {"oil", "filter", "clock", "warn", "wrench"}


def problems(s):
    out = []
    segs = s.get("segments") or []
    if not 18 <= len(segs) <= 32:
        out.append(f"has {len(segs)} segments (want 22-28)")
    total = sum(len(x.get("text", "")) for x in segs)
    if not 3800 <= total <= 6500:
        out.append(f"narration is {total} characters (want 4500-5500)")
    ids = [x.get("id") for x in segs]
    if len(set(ids)) != len(ids):
        out.append("segment ids are not unique")
    for x in segs:
        sid, sc = x.get("id"), x.get("scene")
        if sc not in VALID_SCENES:
            out.append(f"{sid}: unknown scene {sc!r}")
        if not x.get("text") or not x.get("caption"):
            out.append(f"{sid}: needs text and caption")
        if re.search(r"[\[\]{}*#_]|\(.*\)", x.get("text", "")):
            out.append(f"{sid}: narration has brackets/markup that would be read aloud")
        if not re.search(r"[஀-௿]", x.get("text", "")):
            out.append(f"{sid}: narration must be Tamil script (Tanglish)")
        if sc == "part" and x.get("part") not in PARTS:
            out.append(f"{sid}: part must be one of {sorted(PARTS)}")
        if sc == "tip" and x.get("icon") not in ICONS:
            out.append(f"{sid}: icon must be one of {sorted(ICONS)}")
        if sc == "tips_title" and (len(x.get("tips") or []) != 3 or any(t[0] not in ICONS for t in x["tips"])):
            out.append(f"{sid}: tips must be 3 items [icon, TITLE, sub]")
        if sc == "stat" and (not x.get("stat") or x.get("stat_visual", "plain") not in ("air_fuel", "compression", "plain")):
            out.append(f"{sid}: stat needs stat and stat_visual")
        if sc == "myth" and not x.get("myth"):
            out.append(f"{sid}: myth needs the myth text")
        if len(x.get("caption", "")) > 34:
            out.append(f"{sid}: caption too long")
    if segs and segs[0].get("scene") != "hook":
        out.append("first segment must be the hook")
    if segs and segs[-1].get("scene") != "outro":
        out.append("last segment must be the outro")
    pos = {i: k for k, i in enumerate(ids)}
    for sh in s.get("shorts") or []:
        ks = [pos.get(i) for i in sh.get("segments", [])]
        if None in ks or ks != list(range(ks[0], ks[0] + len(ks))):
            out.append(f"short {sh.get('name')!r}: segments must be existing, consecutive ids")
            continue
        secs = sum(len(segs[k]["text"]) for k in ks) / 15
        if not 15 <= secs <= 70:
            out.append(f"short {sh.get('name')!r}: about {secs:.0f}s (want 20-55)")
    if not (s.get("shorts") and s.get("title") and s.get("description")):
        out.append("needs title, description and shorts")
    return out


def write(topic, angle="", note="", tries=3):
    model = tg._models("text")[0]
    example = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    prompt = (RULES + "\nSCENE CATALOGUE:\n" + SCENES +
              "\nEXAMPLE of a finished script (another topic; do not copy its narration):\n" +
              json.dumps(example, ensure_ascii=False) +
              f"\n\nNOW WRITE THE SCRIPT FOR THIS TOPIC: {topic}\n" + (f"Angle / notes: {angle}\n" if angle else "") +
              (f"The previous version was rejected by the channel owner. Their note: {note}\n" if note else ""))
    feedback = ""
    for attempt in range(tries):
        body = {"contents": [{"parts": [{"text": prompt + feedback}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.8}}
        res = tg._post(model, body)
        txt = "".join(p.get("text", "") for p in res["candidates"][0]["content"]["parts"])
        try:
            s = json.loads(txt)
        except json.JSONDecodeError as e:
            feedback = f"\n\nYour last reply was not valid JSON ({e}). Reply with only the JSON object."
            continue
        bad = problems(s)
        print(f"writer attempt {attempt + 1}: {len(s.get('segments', []))} segments, problems: {bad or 'none'}")
        if not bad:
            s.setdefault("voice_speed", 1.0)
            return s
        feedback = "\n\nYour last script had these problems, fix them all:\n- " + "\n- ".join(bad) + \
                   "\n\nYour last script was:\n" + txt
    raise RuntimeError("script still has problems: " + "; ".join(bad))


def to_markdown(s):
    out = [f"# {s['title']}", "", s.get("description", ""), "",
           f"**Shorts:** " + "; ".join(x["name"] for x in s.get("shorts", [])), ""]
    for i, x in enumerate(s["segments"], 1):
        out += [f"## {i}. {x['caption']}  ·  scene: {x['scene']}", "", x["text"], ""]
    return "\n".join(out)


if __name__ == "__main__":
    script = write(*sys.argv[1:3])
    Path(sys.argv[3]).write_text(json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", sys.argv[3])
