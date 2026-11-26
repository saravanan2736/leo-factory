"""The episode script format every step of the pipeline reads."""

SPEAKERS = ["Leo", "Mia", "Mr. Rao", "Narrator", "none"]
MOODS = ["funny", "heartwarming", "exciting", "sad", "mysterious", "calm"]

EXAMPLE = {
    "title": "Leo vs. the Automatic Door",
    "hook": "This door keeps running away from me!",
    "mood": "funny",
    "description": "Leo meets his first automatic door... and it will NOT stay still.",
    "hashtags": ["#robot", "#animation", "#funny", "#shorts", "#leotherobot"],
    "shots": [
        {
            "characters": ["Leo"],
            "image_prompt": "Leo stands in front of a supermarket glass sliding door, the door wide open, Leo leaning forward curiously, wide shot, morning light",
            "motion_prompt": "the glass doors slide open and Leo jumps back in surprise",
            "animate": True,
            "speaker": "Leo",
            "line": "Beep? Hello, door?",
            "caption": "Hello... door?",
            "duration": 5,
        }
    ],
}


class ScriptError(ValueError):
    pass


def validate(script: dict, max_seconds: int = 60) -> dict:
    """Check and lightly repair a script. Raises ScriptError if unusable."""
    if not isinstance(script, dict):
        raise ScriptError("script is not a JSON object")
    for key in ("title", "shots"):
        if key not in script:
            raise ScriptError(f"missing '{key}'")
    shots = script["shots"]
    if not isinstance(shots, list) or not 4 <= len(shots) <= 8:
        raise ScriptError(f"need 4-8 shots, got {len(shots) if isinstance(shots, list) else 'none'}")
    if script.get("mood") not in MOODS:
        script["mood"] = "funny"
    script["title"] = str(script["title"]).strip()[:80]
    script.setdefault("hook", "")
    script.setdefault("description", script["title"])
    tags = script.get("hashtags") or []
    script["hashtags"] = [t if t.startswith("#") else f"#{t}" for t in map(str, tags)][:8]

    for i, s in enumerate(shots, 1):
        if not isinstance(s, dict) or not str(s.get("image_prompt", "")).strip():
            raise ScriptError(f"shot {i} has no image_prompt")
        s["id"] = i
        s["speaker"] = s.get("speaker") if s.get("speaker") in SPEAKERS else "none"
        s["line"] = str(s.get("line") or "").strip()
        if not s["line"]:
            s["speaker"] = "none"
        s["caption"] = str(s.get("caption") or "").strip()[:90]
        s["characters"] = [c for c in (s.get("characters") or []) if isinstance(c, str)]
        s["motion_prompt"] = str(s.get("motion_prompt") or "").strip() or "slow camera push in"
        s["animate"] = bool(s.get("animate", False))
        try:
            d = float(s.get("duration", 5))
        except (TypeError, ValueError):
            d = 5.0
        s["duration"] = min(max(d, 2.0), 8.0)

    total = sum(s["duration"] for s in shots)
    if total > max_seconds:
        k = max_seconds / total
        for s in shots:
            s["duration"] = round(max(2.0, s["duration"] * k), 2)
    return script
