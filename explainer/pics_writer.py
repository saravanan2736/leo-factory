"""Gemini writes a picture-explainer script (any topic) for pics.py: Tanglish narration, short English
on-screen text, and an English picture description for every scene.

    python pics_writer.py "<topic>" "<angle / notes>" <out_script.json>
"""
import json
import re
import sys
from pathlib import Path

import tts_gemini as tg
import writer

LAYOUTS = """
hook      First segment. Full-screen picture, big title over it. Fields: caption (the hook, a question or shock
          line, max 28 chars), sub (short English line), images (1-2).
image     Full-screen picture with a slow camera move, title at the top. Fields: caption, sub (optional short
          line), label (optional 1-3 word tag shown on the picture), images (1-3; one per ~6 seconds of narration).
points    Picture + 2-4 short English bullet lines that appear one by one while they are said.
          Fields: caption, points (2-4 lines, each max ~40 chars), images (1).
stat      One big number over a blurred picture. Fields: caption, stat (e.g. "₹2 lakh crore", "≈ 270 km/h",
          "1 in 3"), sub (what the number means), images (1).
compare   Two pictures side by side with labels and a VS badge. Fields: caption, labels (2 short UPPERCASE
          labels), images (exactly 2: left thing, right thing).
question  Darkened picture with a big "?" and a question. Use for curiosity: ask, then answer in the next segments.
          Fields: caption (the question, max 34 chars), sub (optional), images (1).
outro     Last segment: subscribe card. Fields: caption, next (4 UPPERCASE next-topic ideas, each at most 14 characters, e.g. "BLACK BOX"), images (1).
"""

RULES = """
You write scripts for the Tamil YouTube channel "Scarf and Bolts": short, gripping explainers about how things
work and why things are the way they are (everyday tech, vehicles, trains, planes, space, science, surprising
facts). The goal: people click, keep watching to the end, and subscribe.

Narration ("text"): spoken Tanglish = Tamil in Tamil script, with English technical words in English letters.
Friendly and energetic, like an excited friend explaining something amazing. Numbers as digits. No emojis, no
stage directions, nothing in brackets: every character is read aloud.
On-screen text (caption, sub, label, points, labels, stat): short ENGLISH; captions in UPPERCASE, max ~28 chars.

Make it gripping:
- Open with a hook in the first 2 sentences: a surprising fact, a mystery, or a question the viewer can't answer.
- Keep curiosity loops open ("ஆனா இதுல ஒரு twist இருக்கு..."), answer them a bit later.
- Use examples Tamil viewers know (Chennai metro, Indian Railways, ISRO, UPI, summer heat, Tamil Nadu roads).
- One idea per segment. Short sentences. No filler, no "in this video we will see" padding.
- End with a quick recap and a question for the comments, then the outro.

Accuracy matters more than drama: only state facts that are true. No made-up statistics, dates or names.
If you are not sure of an exact number, say it roughly ("around", "more than") or leave it out.

Pictures ("images"): each an ENGLISH description for an AI image generator, 12-35 words, of one concrete scene
that SHOWS what the narration says at that moment (object, setting, angle, lighting). Rules for pictures:
- NO text, letters, numbers, labels, signs, screens with writing, charts or diagrams (the generator can't write).
- No real famous people, no brand names or logos. People are ordinary Indian people.
- Prefer close-ups, cutaways, dramatic angles and real-world settings in India where it fits.
- Keep the same main object looking consistent between pictures (repeat its key details).

Structure: 16-24 segments, about 4 to 5.5 minutes when read (around 3800-5200 characters of narration in total;
each segment 80-330 characters). Use at least 4 different layouts; at least one "question" and one "compare" or
"stat". Segment ids: short snake_case, unique.

Also give:
- "title": YouTube title (English or Tanglish), curiosity-driven but honest, under 65 characters.
- "short_title": the plain topic in English (e.g. "How planes fly").
- "description": 2-4 lines for YouTube, plus 5-8 hashtags at the end.
- "tags": 8-15 tags.
- "shorts": 3 Shorts cut from the video, each {"name": ..., "segments": [ids of CONSECUTIVE segments]}, each
  20-55 seconds of narration (about 15 characters per second), starting with a segment that hooks on its own.

Reply with only the JSON object: {"title", "short_title", "topic", "description", "tags", "shorts", "segments": [...]}.
Each segment: {"id", "scene", "caption", "text", "images": [...], ...layout fields}.
"scene" is the layout NAME, exactly one word from: hook, image, points, stat, compare, question, outro.
"""

VALID = {"hook", "image", "points", "stat", "compare", "question", "outro"}


def repair(s):
    """Weaker fallback models sometimes put the layout under another key, or a description in "scene".
    Take the layout name from any likely field, else work it out from the fields the segment has."""
    segs = s.get("segments") or []
    for i, x in enumerate(segs):
        if not isinstance(x, dict) or x.get("scene") in VALID:
            continue
        for k in ("layout", "type", "kind", "scene_type", "template", "scene"):
            v = str(x.get(k, "")).strip().lower()
            if v in VALID:
                x["scene"] = v
                break
        else:
            if i == 0:
                x["scene"] = "hook"
            elif i == len(segs) - 1 and x.get("next"):
                x["scene"] = "outro"
            elif x.get("stat"):
                x["scene"] = "stat"
            elif x.get("points"):
                x["scene"] = "points"
            elif x.get("labels") and len(x.get("images") or []) == 2:
                x["scene"] = "compare"
            elif str(x.get("caption", "")).strip().endswith("?"):
                x["scene"] = "question"
            else:
                x["scene"] = "image"
    return s


def problems(s):
    out = []
    segs = s.get("segments") or []
    if not 14 <= len(segs) <= 28:
        out.append(f"has {len(segs)} segments (want 16-24)")
    total = sum(len(x.get("text", "")) for x in segs)
    if not 3300 <= total <= 6000:
        out.append(f"narration is {total} characters (want 3800-5200)")
    ids = [x.get("id") for x in segs]
    if len(set(ids)) != len(ids):
        out.append("segment ids are not unique")
    for x in segs:
        sid, sc, imgs = x.get("id"), x.get("scene"), x.get("images") or []
        if sc not in VALID:
            out.append(f"{sid}: unknown scene {sc!r}")
        if not x.get("text") or not x.get("caption"):
            out.append(f"{sid}: needs text and caption")
        if re.search(r"[\[\]{}*#_]|\(.*\)", x.get("text", "")):
            out.append(f"{sid}: narration has brackets/markup that would be read aloud")
        if not re.search(r"[஀-௿]", x.get("text", "")):
            out.append(f"{sid}: narration must be Tamil script (Tanglish)")
        if not imgs or not all(isinstance(p, str) and len(p.split()) >= 6 for p in imgs):
            out.append(f"{sid}: needs images (English picture descriptions, 12-35 words each)")
        if len(imgs) > 3:
            out.append(f"{sid}: at most 3 images")
        if sc == "compare" and (len(imgs) != 2 or len(x.get("labels") or []) != 2):
            out.append(f"{sid}: compare needs exactly 2 images and 2 labels")
        if sc == "points" and not 2 <= len(x.get("points") or []) <= 4:
            out.append(f"{sid}: points needs 2-4 lines")
        if sc == "stat" and not x.get("stat"):
            out.append(f"{sid}: stat needs the number")
        if len(x.get("caption", "")) > 36:
            out.append(f"{sid}: caption too long")
        for p in imgs:
            if isinstance(p, str) and re.search(r"\b(text|words?|letters?|label(l)?ed|sign that says|written|caption)\b",
                                               p, re.I):
                out.append(f"{sid}: picture description asks for text/labels (the generator can't write)")
                break
    if segs and segs[0].get("scene") != "hook":
        out.append("first segment must be the hook")
    if segs and segs[-1].get("scene") != "outro":
        out.append("last segment must be the outro")
    if len({x.get("scene") for x in segs}) < 4:
        out.append("use at least 4 different layouts")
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


REVIEW = """You are a strict fact-checker and video editor for a Tamil educational YouTube channel.
Check this script (narration is Tamil/Tanglish). Report ONLY real problems:
1. Facts: anything false, doubtful, exaggerated, or a made-up number/percentage/date/name.
2. Pictures: a picture description that does not show what its segment's narration says, or that needs text.
3. Boring: a segment that only repeats what was already said.
Reply with only a JSON list of short English strings "segment_id: problem -> fix". Empty list if all good.
"""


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
    prompt = (RULES + "\nLAYOUTS:\n" + LAYOUTS +
              f"\n\nNOW WRITE THE SCRIPT FOR THIS TOPIC: {topic}\n" + (f"Angle / notes: {angle}\n" if angle else "") +
              (f"The previous version was rejected by the channel owner. Their note: {note}\n" if note else ""))
    feedback, bad = "", []
    for attempt in range(tries):
        body = {"contents": [{"parts": [{"text": prompt + feedback}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.85}}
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
            s["format"] = "pics"
            return s
        feedback = "\n\nYour last script had these problems, fix them all:\n- " + "\n- ".join(bad) + \
                   "\n\nYour last script was:\n" + txt
    raise RuntimeError("script still has problems: " + "; ".join(bad))


to_markdown = writer.to_markdown

if __name__ == "__main__":
    script = write(*sys.argv[1:3])
    Path(sys.argv[3]).write_text(json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", sys.argv[3])
