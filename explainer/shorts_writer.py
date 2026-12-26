"""Gemini writes 3 stand-alone Shorts about one topic (no long video), using the scenes of the episode's format:
engine (writer.py / engine_long.py), pc (pc_writer.py / pc.py) or world (world_writer.py / world.py).

    python shorts_writer.py <engine|pc|world> "<topic>" "<angle / notes>" <out_script.json>
"""
import json
import re
import sys
from pathlib import Path

import pc_writer
import tts_gemini as tg
import world_writer
import writer as engine_writer

WRITERS = {"engine": engine_writer, "pc": pc_writer, "world": world_writer}
COUNT = 3                       # Shorts per topic
MIN_CHARS, MAX_CHARS = 360, 780  # narration of one Short: about 23-50 s at the Shorts voice speed

STRUCTURE = f"""
FORMAT: there is NO long video. Write exactly {COUNT} separate YouTube Shorts (vertical, 25-45 seconds each) about
the topic. Someone will see just ONE of them, by accident, while scrolling, so every Short must make full sense
alone: never refer to another Short, a "part 1", a "full video", or something "we saw earlier".

Each Short answers ONE specific question or reveals ONE surprising thing about the topic. The {COUNT} Shorts take
clearly different angles (e.g. how it works / a common myth or mistake / a surprising fact with the reason behind
it), and never repeat the same explanation.

Most people swipe away in the first 2 seconds. Shape of each Short, 4-6 segments, {MIN_CHARS + 60}-{MAX_CHARS - 80}
characters of narration in total, each segment one idea and at most 170 characters (the picture changes with it):
1. HOOK (first segment, at most 110 characters): the first sentence has at most 9 words and is a question the viewer
   can't answer, a surprising true fact, or something they do every day and do wrong. Speak to them ("நீங்க",
   "உங்க வீட்ல"), name the object at once, and do NOT give the answer yet. No greeting, no channel name, no "today we
   will see", no "do you know that". Its caption is the hook in 2-5 strong words, not the topic's name.
2. The second segment raises the tension (why the obvious answer is wrong, or what goes on that nobody sees).
3. The explanation: one clear chain of cause and effect, simple words, one everyday example. About halfway, one short
   line that makes them wait for the end ("ஆனா இங்கதான் twist"). Something new on screen every segment (never the same
   scene twice in a row). Name real things (fan, bike, phone, rice...) often: they are shown when they are said.
4. PAYOFF (last segment): the answer to the hook, short and satisfying, and its last sentence leads naturally back to
   the first sentence, because Shorts play in a loop. End there. No "subscribe", no summary, no goodbye.
In "hook" scenes the FIRST node is the star: it is shown huge, so it must be the thing the first sentence is about.
Never use the scenes outro, recap or outro_recap. Use at least 3 different scenes in each Short.

Reply with only this JSON object:
{{"title": the topic as a short Tanglish or English title, "short_title": the plain topic in English,
 "description": 1-2 lines plus 5-8 hashtags, "tags": 8-15 search tags,
 "shorts": [{{"name": the YouTube title of this Short (Tanglish or English, curiosity-driven but honest, 20-70
             characters, no hashtags), "description": 1-2 lines about this Short, "segments": [its segment ids in order]}}],
 "segments": [all segments of Short 1, then Short 2, then Short 3; every segment belongs to exactly one Short]}}
Each segment: {{"id" (unique short snake_case), "scene", "caption", "text", ...scene fields}}.
"scene" is the scene NAME, exactly one word from the catalogue.
"""
# checks of the long-video writers that don't apply to Shorts
LONG_ONLY = re.compile(r"^(has \d+ segments|narration is \d+|first segment must|last segment must|use at least|short ')|"
                       r"same scene 3 times")


def rules(w):
    head = w.RULES.split("\nStructure:")[0]                       # tone, language, accuracy: shared with the long videos
    head = re.sub(r"Use a good mix:.*?in a row\.\n?", "", head, flags=re.S)
    return head + "\n" + STRUCTURE


def problems(s, w):
    segs, shorts = s.get("segments"), s.get("shorts")
    if not (isinstance(segs, list) and segs and all(isinstance(x, dict) for x in segs)):
        return ["segments must be a list of objects"]
    if not (isinstance(shorts, list) and len(shorts) == COUNT and
            all(isinstance(x, dict) and isinstance(x.get("segments"), list) and x["segments"] for x in shorts)):
        return [f"needs exactly {COUNT} shorts, each with a list of segment ids"]
    ids = [x.get("id") for x in segs]
    if [i for sh in shorts for i in sh["segments"]] != ids:
        return ["segments must be listed in the order of the shorts, each used by exactly one short"]
    out = [p for p in w.problems(s) if not LONG_ONLY.search(p)]
    by = dict(zip(ids, segs))
    for n, sh in enumerate(shorts, 1):
        mine = [by[i] for i in sh["segments"]]
        scenes = [x.get("scene") for x in mine]
        size = sum(len(x.get("text", "")) for x in mine)
        if not 4 <= len(mine) <= 6:
            out.append(f"short {n}: has {len(mine)} segments (want 4-6)")
        if not MIN_CHARS <= size <= MAX_CHARS:
            out.append(f"short {n}: narration is {size} characters (want {MIN_CHARS + 60}-{MAX_CHARS - 80})")
        if len(mine[0].get("text", "")) > 140:
            out.append(f"short {n}: the hook segment is too long (max 110 characters)")
        if len(re.split(r"(?<=[.!?])\s", mine[0].get("text", "").strip())[0].split()) > 12:
            out.append(f"short {n}: the first sentence is too long (max 9 words)")
        if len(str(mine[0].get("caption", "")).split()) > 6:
            out.append(f"short {n}: the hook caption is too long (2-5 words)")
        for x in mine:
            if len(x.get("text", "")) > 230:
                out.append(f"{x.get('id')}: too long for one picture ({len(x['text'])} characters, max 170): split it")
        if {"outro", "recap", "outro_recap"} & set(scenes):
            out.append(f"short {n}: must not use outro or recap scenes")
        if any(a == b for a, b in zip(scenes, scenes[1:])):
            out.append(f"short {n}: same scene twice in a row")
        if len(set(scenes)) < 3:
            out.append(f"short {n}: use at least 3 different scenes")
        if not 10 <= len(str(sh.get("name", ""))) <= 80 or "#" in str(sh.get("name", "")):
            out.append(f"short {n}: name must be a title of 20-70 characters without hashtags")
        if re.search(r"full video|subscribe|முழு வீடியோ", " ".join(x.get("text", "") for x in mine), re.I):
            out.append(f"short {n}: must not mention a full video or subscribing")
    return out


REVIEW = """You are a strict fact-checker and Shorts editor for an educational Tamil YouTube channel.
Below are 3 separate Shorts (narration is Tamil/Tanglish). Report ONLY real problems:
1. Facts: anything false, doubtful, exaggerated, or a made-up number/date/name.
2. Scene fit: a segment whose narration does not match its scene's FIXED visuals (catalogue below).
3. A Short that does not make sense alone, whose hook is weak, gives the answer away at once or is never answered, or
   that repeats another Short.
Reply with only a JSON list of short English strings "segment_id: problem -> fix". Empty list if all good.

SCENE CATALOGUE:
"""


def _json(prompt, temperature):
    res = tg.ask({"contents": [{"parts": [{"text": prompt}]}],
                  "generationConfig": {"responseMimeType": "application/json", "temperature": temperature}})
    return "".join(p.get("text", "") for p in res["candidates"][0]["content"]["parts"])


def review(s, w):
    try:
        out = json.loads(_json(REVIEW + w.SCENES + "\nSCRIPT:\n" + json.dumps(s, ensure_ascii=False), 0))
        return [str(x) for x in out] if isinstance(out, list) else []
    except json.JSONDecodeError:
        return []


def write(fmt, topic, angle="", note="", tries=4):
    fmt = fmt if fmt in WRITERS else "engine"
    w = WRITERS[fmt]
    prompt = (rules(w) + "\nSCENE CATALOGUE:\n" + w.SCENES +
              f"\n\nNOW WRITE THE {COUNT} SHORTS FOR THIS TOPIC: {topic}\n" +
              (f"Angle / notes: {angle}\n" if angle else "") +
              (f"The previous version was rejected by the channel owner. Their note: {note}\n" if note else ""))
    feedback, bad = "", ["no valid reply"]
    for attempt in range(tries):
        txt = _json(prompt + feedback, 0.8)
        try:
            s = json.loads(txt)
            if not isinstance(s, dict):
                raise ValueError("not an object")
        except ValueError as e:
            feedback = f"\n\nYour last reply was not valid JSON ({e}). Reply with only the JSON object."
            continue
        bad = problems(getattr(w, "repair", lambda x: x)(s), w)
        if not bad:
            bad = review(s, w)
            if bad and attempt == tries - 1:   # last round: keep the script, but say what the checker thought
                s["review_notes"], bad = bad, []
        print(f"shorts writer attempt {attempt + 1}: {len(s.get('segments') or [])} segments, problems: {bad or 'none'}")
        if not bad:
            s.setdefault("voice_speed", 1.0)
            s["shorts_only"] = True            # the renderer and uploader skip the long video
            if fmt != "engine":
                s["format"] = fmt
            return s
        feedback = "\n\nYour last script had these problems, fix them all:\n- " + "\n- ".join(bad) + \
                   "\n\nYour last script was:\n" + txt
    raise RuntimeError("script still has problems: " + "; ".join(bad))


to_markdown = engine_writer.to_markdown

if __name__ == "__main__":
    script = write(*sys.argv[1:4])
    Path(sys.argv[4]).write_text(json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", sys.argv[4])
