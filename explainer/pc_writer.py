"""Gemini writes a computer explainer script (Tanglish narration) using only scenes pc.py can draw.

    python pc_writer.py "<topic>" "<angle / notes>" <out_script.json>
"""
import json
import re
import sys
from pathlib import Path

import tts_gemini as tg
import writer

NODES = ("keyboard, mouse, cpu, ram, ssd, hdd, gpu, screen, psu, wifi, internet, bios, speaker, camera, phone, "
         "battery, charger, server, router, usb, printer, cloud, user, app, cache, board")

# What every scene shows, and the fields it needs. Keep in step with pc.py.
SCENES = f"""
hook       Animated motherboard with data racing along the copper, big title over it. Fields: caption (the hook,
           max 40 chars), sub (short English line).
part       The motherboard, camera zooms to ONE part which lights up + info card. Fields: part (one of: board, cpu,
           ram, gpu, ssd, chipset, power, vrm, io, bios), title, facts (2-4 short English lines).
flow       2-5 things in a row with data packets flowing from one to the next (e.g. keyboard → cpu → screen).
           Fields: nodes (2-5 from: {NODES}), labels (same count, short UPPERCASE), sub (one line).
cpu_core   Inside the CPU: cores busy with instructions to a clock beat, cache block. Fields: cores (1-16),
           ghz (e.g. "4.2"), title, facts (2-4 lines).
binary     8 switches = 1 byte flipping on: place values 128..1, the sum, and the letter it means.
           Fields: word (1-4 plain letters, e.g. "HI") OR number (0-255), sub.
clock      A clock wave speeding up, counter climbing to billions of ticks per second. Fields: ghz (number).
bars       2-5 animated bars with numbers counting up, to compare amounts. Fields: items (list of
           {{"label", "value" (number), "unit"}}), note (optional line). Only TRUE, typical numbers.
storage    Hard disk (spinning platter, arm moving) and/or SSD (electrons in chip cells). Fields: mode (hdd, ssd, both).
ram_cells  Grid of RAM cells charging, leaking, refreshed; then POWER OFF and everything is lost. Fields: sub.
gpu_cores  Left: CPU with 8 big cores paints a picture pixel by pixel; right: GPU with thousands of cores paints
           it all at once. Fields: caption.
heat       CPU heating up, heat into the heatsink, fan turns on and blows it away, thermometer. Fields: temp
           (typical max °C), title, facts (2-4 lines).
power      Wall AC wave (230 V) → PSU → steady DC lines 12 V / 5 V / 3.3 V. Fields: caption.
stat       A big number card. Fields: stat (e.g. "5 nm", "1 TB", "3 GHz"), sub (what it means), facts (0-3 lines).
tip        One piece of advice: a drawing of one thing + icon + info card. Fields: node (from the list above),
           icon (warn or wrench), title, facts (2-3 lines).
myth       MYTH stamp + quote, then FACT with the thing and facts. Fields: myth (the wrong belief, short),
           fact_caption, node, facts (2-3 lines).
recap      3-4 cards, each a small drawing + one line. Fields: items (list of [node, "short line"]).
outro      End card: subscribe + comment prompt + 4 next-topic chips. Fields: caption, next (4 UPPERCASE topics,
           each at most 14 characters).
"""

RULES = """
You write scripts for the Tamil YouTube channel "Scarf and Bolts": how machines and technology really work.
This series: computers and their parts (CPU, RAM, storage, GPU, power, cooling, how data moves).

Narration ("text"): spoken Tanglish = Tamil in Tamil script, with English technical words in English letters
(CPU, RAM, GHz, SSD...). Friendly, clear, energetic, like explaining to a friend. Numbers as digits.
No emojis, no stage directions, nothing in brackets: every character is read aloud by a voice.
On-screen text (caption, title, facts, sub, labels...): short ENGLISH, captions in UPPERCASE, max ~30 characters.

Make it gripping: open with a surprising fact or a question the viewer can't answer, keep curiosity loops
open ("ஆனா இதுல ஒரு twist இருக்கு..."), use everyday examples Tamil viewers know (phone, laptop, games, UPI
apps, power cuts), one idea per segment, short sentences, no "in this video we will see" padding.

Accuracy matters more than drama: only state facts that are true for typical home computers today. No made-up
statistics, numbers, dates or names. If unsure, say it roughly ("around", "more than") or leave it out.
Every scene has FIXED animated visuals (catalogue below): the narration of that segment must match what is on
screen. Choose the scene that SHOWS what is said; use "stat" or "tip" only when nothing else fits.
Use a good mix: at least 6 different scenes in one video, never the same scene 3 times in a row.

Structure: 18-26 segments, about 4.5 to 6 minutes when read (around 4200-5500 characters of narration in total;
each segment 80-330 characters). First segment "hook", last "recap" then "outro". Segment ids: short snake_case.

Also give:
- "title": YouTube title (Tanglish or English), curiosity-driven but honest, under 65 characters.
- "short_title": the plain topic in English (e.g. "How a CPU works").
- "description": 2-4 lines for YouTube, plus 5-8 hashtags at the end.
- "tags": 8-15 tags.
- "shorts": 3 Shorts cut from the video, each {"name": ..., "segments": [ids of CONSECUTIVE segments]}, each
  20-55 seconds of narration (about 15 characters per second), starting with a segment that hooks on its own,
  not including the outro.

Reply with only the JSON object: {"title", "short_title", "topic", "description", "tags", "shorts", "segments": [...]}.
Each segment: {"id", "scene", "caption", "text", ...scene fields}.
"scene" is the scene NAME, exactly one word from the catalogue.
"""

VALID = {"hook", "part", "flow", "cpu_core", "binary", "clock", "bars", "storage", "ram_cells", "gpu_cores",
         "heat", "power", "stat", "tip", "myth", "recap", "outro"}
NODE_SET = {n.strip() for n in NODES.split(",")}
PARTS = {"board", "cpu", "ram", "gpu", "ssd", "chipset", "power", "vrm", "io", "bios"}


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
        if sc == "part" and x.get("part") not in PARTS:
            out.append(f"{sid}: part must be one of {sorted(PARTS)}")
        if sc == "clock":
            try:
                ok = 0.001 <= float(re.sub(r"[^\d.]", "", str(x.get("ghz")))) <= 7
            except ValueError:
                ok = False
            if not ok or re.search(r"\bfps\b|60 ?hz", str(x.get("text", "")).lower()):
                out.append(f"{sid}: clock is only for a processor clock; ghz must be its true speed in GHz (0.001-7)")
        if sc == "flow" and not (2 <= len(x.get("nodes") or []) <= 5 and set(x["nodes"]) <= NODE_SET):
            out.append(f"{sid}: flow needs 2-5 nodes from the node list")
        if sc in ("tip", "myth") and x.get("node") not in NODE_SET:
            out.append(f"{sid}: node must be from the node list")
        if sc == "bars":
            items = x.get("items") or []
            ok = 2 <= len(items) <= 5 and all(isinstance(i, dict) and i.get("label") for i in items)
            try:
                [float(str(i.get("value")).replace(",", "")) for i in items]
            except (TypeError, ValueError):
                ok = False
            if not ok:
                out.append(f"{sid}: bars needs 2-5 items with label and a numeric value")
        if sc == "binary" and not (re.fullmatch(r"[A-Za-z]{1,4}", str(x.get("word", ""))) or
                                   str(x.get("number", "")).isdigit()):
            out.append(f"{sid}: binary needs word (1-4 letters) or number (0-255)")
        if sc == "storage" and x.get("mode") not in ("hdd", "ssd", "both"):
            out.append(f"{sid}: storage mode must be hdd, ssd or both")
        if sc == "stat" and not x.get("stat"):
            out.append(f"{sid}: stat needs the number")
        if sc == "myth" and not x.get("myth"):
            out.append(f"{sid}: myth needs the myth text")
        if sc == "recap" and not (2 <= len(x.get("items") or []) <= 4):
            out.append(f"{sid}: recap needs 2-4 items [node, line]")
    if segs and segs[0].get("scene") != "hook":
        out.append("first segment must be the hook")
    if segs and segs[-1].get("scene") != "outro":
        out.append("last segment must be the outro")
    if len({x.get("scene") for x in segs}) < 6:
        out.append("use at least 6 different scenes")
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


REVIEW = """You are a strict fact-checker and video editor for an educational YouTube channel about computers.
Check this script (narration is Tamil/Tanglish). Report ONLY real problems:
1. Facts: anything false, doubtful, exaggerated, or a made-up number/date/name.
2. Scene fit: a segment whose narration does not match its scene's FIXED visuals (catalogue below).
Reply with only a JSON list of short English strings "segment_id: problem -> fix". Empty list if all good.

SCENE CATALOGUE:
""" + SCENES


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
            s["format"] = "pc"
            return s
        feedback = "\n\nYour last script had these problems, fix them all:\n- " + "\n- ".join(bad) + \
                   "\n\nYour last script was:\n" + txt
    raise RuntimeError("script still has problems: " + "; ".join(bad))


to_markdown = writer.to_markdown

if __name__ == "__main__":
    script = write(*sys.argv[1:3])
    Path(sys.argv[3]).write_text(json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", sys.argv[3])
