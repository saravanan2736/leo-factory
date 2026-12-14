"""Transcribe each voice clip back to text with Gemini, to catch skipped or extra words."""
import base64, json, os, sys, time
from pathlib import Path
import requests

API = "https://generativelanguage.googleapis.com/v1beta"
KEY = os.environ["GEMINI_API_KEY"]
PROMPT = ("Transcribe this speech exactly as spoken, word for word. It is Tamil mixed with English words. "
          "Write Tamil words in Tamil script and English words in English letters. Output only the transcript.")


def model():
    r = requests.get(f"{API}/models", params={"pageSize": 200}, headers={"x-goog-api-key": KEY}, timeout=30)
    names = [m["name"].split("/", 1)[1] for m in r.json()["models"]
             if "generateContent" in m.get("supportedGenerationMethods", [])]
    flash = [n for n in names if "flash" in n and not any(b in n for b in ("tts", "image", "live", "lite", "audio", "preview"))]
    return sorted(flash, key=lambda n: -float(n.split("-")[1]) if n.split("-")[1].replace(".", "").isdigit() else 0)[0]


def main(script_path, *dirs):
    script = json.loads(Path(script_path).read_text(encoding="utf-8"))
    m = model(); print("model:", m)
    for d in dirs:
        print("\n=====", d)
        for seg in script["segments"]:
            data = base64.b64encode((Path(d) / f"{seg['id']}.wav").read_bytes()).decode()
            body = {"contents": [{"parts": [{"text": PROMPT}, {"inlineData": {"mimeType": "audio/wav", "data": data}}]}]}
            for attempt in range(5):
                try:
                    r = requests.post(f"{API}/models/{m}:generateContent", json=body, headers={"x-goog-api-key": KEY}, timeout=180)
                    if r.status_code == 200:
                        break
                except requests.RequestException:
                    pass
                print("  retry", r.status_code); time.sleep(20)
            text = "".join(p.get("text", "") for p in r.json()["candidates"][0]["content"]["parts"])
            print(f"[{seg['id']}] SCRIPT: {seg['text']}\n[{seg['id']}] HEARD:  {text.strip()}\n")
            time.sleep(4)


if __name__ == "__main__":
    main(*sys.argv[1:])
