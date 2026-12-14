"""Make one audio file per script segment with Gemini text-to-speech (free tier, needs GEMINI_API_KEY).

usage: python tts_gemini.py <script.json> <voice_name> <out_dir>
"""
import base64
import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

import requests

API = "https://generativelanguage.googleapis.com/v1beta"
KEY = os.environ["GEMINI_API_KEY"]
STYLE = "Say in casual, energetic Chennai Tamil, like a friendly tech YouTuber: "


def pick_models():
    r = requests.get(f"{API}/models", params={"pageSize": 200}, headers={"x-goog-api-key": KEY}, timeout=30)
    r.raise_for_status()
    names = [m["name"].split("/", 1)[1] for m in r.json()["models"] if "tts" in m["name"]]
    # flash first (bigger free quota), newest first; pro as backup
    names.sort(key=lambda n: ("pro" in n, -float(next((p for p in n.replace("-", " ").split()
                                                         if p.replace(".", "").isdigit()), 0))))
    print("TTS models:", names)
    return names


def speak(models, text, voice):
    body = {"systemInstruction": {"parts": [{"text": STYLE.rstrip(": ") + ". Speak only the user's text."}]},
            "contents": [{"parts": [{"text": text}]}],
            "generationConfig": {"responseModalities": ["AUDIO"],
                                 "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}}}
    last = ""
    for attempt in range(6):
        for model in models:
            try:
                r = requests.post(f"{API}/models/{model}:generateContent", json=body,
                                  headers={"x-goog-api-key": KEY}, timeout=180)
            except requests.RequestException as e:
                last = f"{model}: {e}"; print("  ", last); continue
            if r.status_code == 200:
                part = r.json()["candidates"][0]["content"]["parts"][0]["inlineData"]
                return base64.b64decode(part["data"]), part.get("mimeType", "")
            last = f"{model} HTTP {r.status_code}: {r.text[:200]}"
            print("  ", last)
        time.sleep(20 * (attempt + 1))
    raise RuntimeError(last)


def main(script_path, voice, out_dir):
    script = json.loads(Path(script_path).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    models = pick_models()
    timing = []
    for seg in script["segments"]:
        expected = len(seg["text"]) * 0.085  # seconds, rough speaking speed
        for take in range(3):
            pcm, mime = speak(models, seg["text"], voice)
            rate = int(mime.split("rate=")[1].split(";")[0]) if "rate=" in mime else 24000
            got = len(pcm) / 2 / rate
            if got < expected * 1.6:
                break
            print(f"   take {take + 1} too long ({got:.1f}s vs ~{expected:.1f}s), probably read extra words; again")
            time.sleep(10)
        raw = out / f"{seg['id']}_raw.wav"
        with wave.open(str(raw), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm)
        wav = out / f"{seg['id']}.wav"
        # 48 kHz, trim silence at both ends
        trim = "silenceremove=start_periods=1:start_threshold=-45dB,areverse," \
               "silenceremove=start_periods=1:start_threshold=-45dB,areverse"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-af", trim, "-ar", "48000", "-ac", "1",
                        str(wav)], check=True)
        raw.unlink()
        secs = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                     str(wav)], capture_output=True, text=True).stdout)
        timing.append({"id": seg["id"], "file": wav.name, "seconds": round(secs, 3)})
        print(f"{voice} {seg['id']}: {secs:.1f}s")
        time.sleep(10)  # stay under the free-tier per-minute limit
    (out / "timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(voice, "total %.1fs" % sum(t["seconds"] for t in timing))


if __name__ == "__main__":
    main(*sys.argv[1:4])
