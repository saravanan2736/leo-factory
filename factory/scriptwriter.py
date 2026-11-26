"""Writes an episode script with a free LLM API (Gemini first, Groq as backup)."""
import json
import re

import requests

from .config import has_secret, secret
from .schema import EXAMPLE, MOODS, SPEAKERS, ScriptError, validate
from .util import ROOT, log

PROMPT = """You are the head writer of a family-friendly animated YouTube Shorts series.

=== SERIES BIBLE ===
{bible}

=== YOUR TASK ===
Write episode {id} (season {season}): "{title}"
Logline: {logline}
{notes}
Return ONLY a JSON object with exactly these keys (example of one shot shown):
{example}

Rules:
- 5 to 7 shots, total duration 35-55 seconds; each "duration" is 3-8 seconds.
- Shot 1 is the HOOK: something funny or surprising immediately.
- "image_prompt": ONE still frame: setting, action, pose, camera angle, lighting.
  Refer to characters only by name (Leo, Mia, Mochi, Mr. Rao); never describe their looks.
- "characters": names of characters visible in that shot.
- "motion_prompt": one short sentence describing the movement in that shot.
- "animate": true for the 2-3 most action-packed shots only, false for the rest.
- "speaker": one of {speakers}. "line": what they say, max 12 words, or "" for none.
  Mochi never speaks. Leo speaks in short, simple sentences.
- "caption": on-screen text, max 8 words, tells the story even with sound off.
- "mood": one of {moods}.
- "hashtags": 5 hashtags. "description": 1-2 sentences for YouTube.
- End with a warm or funny payoff; use "Beep... learning!" when it fits.
"""


def _build_prompt(ep: dict) -> str:
    bible = (ROOT / "data" / "character_bible.md").read_text(encoding="utf-8")
    notes = f"\nIMPORTANT feedback from the producer, follow it: {ep['notes']}\n" if ep.get("notes") else ""
    return PROMPT.format(bible=bible, id=ep["id"], season=ep["season"], title=ep["title"],
                         logline=ep["logline"], notes=notes,
                         example=json.dumps(EXAMPLE, indent=2),
                         speakers=", ".join(SPEAKERS), moods=", ".join(MOODS))


def _parse_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ScriptError("no JSON object in model reply")
    return json.loads(text[start:end + 1])


def _gemini(prompt: str, cfg: dict) -> str:
    model = cfg["llm"]["gemini_model"]
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": secret("GEMINI_API_KEY")},
        json={"contents": [{"role": "user", "parts": [{"text": prompt}]}],
              "generationConfig": {"temperature": cfg["llm"]["temperature"],
                                   "responseMimeType": "application/json"}},
        timeout=180)
    r.raise_for_status()
    parts = r.json()["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def _groq(prompt: str, cfg: dict) -> str:
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {secret('GROQ_API_KEY')}"},
        json={"model": cfg["llm"]["groq_model"], "temperature": cfg["llm"]["temperature"],
              "response_format": {"type": "json_object"},
              "messages": [{"role": "user", "content": prompt}]},
        timeout=180)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


PROVIDERS = {"gemini": (_gemini, "GEMINI_API_KEY"), "groq": (_groq, "GROQ_API_KEY")}


def write_script(ep: dict, cfg: dict, mock=False) -> dict:
    if mock:
        return validate(mock_script(ep), cfg["video"]["max_seconds"])
    prompt = _build_prompt(ep)
    errors = []
    for name in cfg["llm"]["providers"]:
        fn, key = PROVIDERS[name]
        if not has_secret(key):
            errors.append(f"{name}: no {key}")
            continue
        for attempt in range(1, cfg["llm"]["retries"] + 2):
            try:
                script = validate(_parse_json(fn(prompt, cfg)), cfg["video"]["max_seconds"])
                script["writer"] = name
                log.info("Script for EP%03d written by %s (%d shots)", int(ep["id"]), name, len(script["shots"]))
                return script
            except (requests.RequestException, ScriptError, json.JSONDecodeError, KeyError, IndexError) as e:
                errors.append(f"{name} try {attempt}: {str(e)[:200]}")
                log.warning("Script attempt failed (%s #%d): %s", name, attempt, str(e)[:200])
    raise RuntimeError("All script writers failed: " + " | ".join(errors))


def mock_script(ep: dict) -> dict:
    """Offline stand-in used by --mock test runs."""
    t = ep["title"]
    return {
        "title": t, "hook": t, "mood": "funny", "writer": "mock",
        "description": ep["logline"], "hashtags": ["#robot", "#animation", "#shorts"],
        "shots": [
            {"characters": ["Leo"], "image_prompt": f"Leo close-up, surprised. {ep['logline']}",
             "motion_prompt": "Leo's eye flickers", "animate": True, "speaker": "Leo",
             "line": "Beep? What is this?", "caption": t, "duration": 5},
            {"characters": ["Leo", "Mochi"], "image_prompt": "Leo and Mochi in the junk shop",
             "motion_prompt": "Mochi's tail swishes", "animate": False, "speaker": "none",
             "line": "", "caption": "Mochi is not impressed", "duration": 4},
            {"characters": ["Leo"], "image_prompt": "Leo tries and fails, comic chaos",
             "motion_prompt": "things fall over", "animate": True, "speaker": "Leo",
             "line": "Oh no. Oh no no no.", "caption": "Things get worse...", "duration": 5},
            {"characters": ["Leo", "Mia"], "image_prompt": "Mia helps Leo, warm light",
             "motion_prompt": "Mia smiles", "animate": False, "speaker": "Mia",
             "line": "It's okay, Leo. Try like this!", "caption": "A little help", "duration": 5},
            {"characters": ["Leo"], "image_prompt": "Leo happy, hearts on his eye screen",
             "motion_prompt": "Leo spins happily", "animate": False, "speaker": "Leo",
             "line": "Beep... learning!", "caption": "Beep... learning!", "duration": 4},
        ],
    }
