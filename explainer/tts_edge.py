"""Make one audio file per script segment with a Microsoft Edge neural voice."""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

import edge_tts


async def speak(text, voice, out, rate):
    await edge_tts.Communicate(text, voice, rate=rate).save(str(out))


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    return float(out.strip())


def main(script_path, voice, out_dir, rate="+8%"):
    script = json.loads(Path(script_path).read_text(encoding="utf-8"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timing = []
    for seg in script["segments"]:
        mp3 = out_dir / f"{seg['id']}.mp3"
        asyncio.run(speak(seg["text"], voice, mp3, rate))
        wav = out_dir / f"{seg['id']}.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp3), "-ar", "48000", "-ac", "1", str(wav)], check=True)
        timing.append({"id": seg["id"], "file": wav.name, "seconds": round(duration(wav), 3)})
    (out_dir / "timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(voice, "total %.1fs" % sum(t["seconds"] for t in timing))


if __name__ == "__main__":
    main(*sys.argv[1:])
