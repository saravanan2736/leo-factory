"""Voice lines with Kokoro TTS (free, Apache-2.0). Falls back to robot beeps in mock mode."""
import math
import random
import struct
import wave
from pathlib import Path

from .util import log

_pipeline = None


def _kokoro(cfg):
    global _pipeline
    if _pipeline is None:
        from kokoro import KPipeline  # heavy import, only when needed
        _pipeline = KPipeline(lang_code=cfg["voice"]["lang_code"])
    return _pipeline


def _kokoro_tts(text, speaker, out: Path, cfg):
    import numpy as np
    import soundfile as sf
    v = cfg["voice"]
    voice = v["voices"].get(speaker, v["voices"]["default"])
    chunks = [audio for _, _, audio in _kokoro(cfg)(text, voice=voice, speed=v["speed"])]
    sf.write(str(out), np.concatenate(chunks), 24000)


def beeps(text: str, out: Path, rate=24000):
    """Cheerful robot beeps, roughly as long as the line would take to say."""
    rnd = random.Random(text)
    n_beeps = max(2, len(text.split()))
    frames = bytearray()
    for _ in range(n_beeps):
        freq, dur = rnd.choice([660, 784, 880, 988, 1175]), rnd.uniform(0.09, 0.18)
        for i in range(int(rate * dur)):
            env = min(1.0, i / 200, (int(rate * dur) - i) / 200)
            frames += struct.pack("<h", int(9000 * env * math.sin(2 * math.pi * freq * i / rate)))
        frames += b"\x00\x00" * int(rate * rnd.uniform(0.05, 0.12))
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))


def synthesize(script: dict, ep_dir: Path, cfg: dict, mock=False) -> dict:
    """Returns {shot_id: Path|None}."""
    out_dir = ep_dir / "voice"
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = "beeps" if mock else cfg["voice"]["engine"]
    result = {}
    for shot in script["shots"]:
        if shot["speaker"] == "none" or not shot["line"]:
            result[shot["id"]] = None
            continue
        out = out_dir / f"shot{shot['id']:02d}.wav"
        if engine == "kokoro":
            _kokoro_tts(shot["line"], shot["speaker"], out, cfg)
        else:
            beeps(shot["line"], out)
        result[shot["id"]] = out
    log.info("Voice: %d lines (%s)", sum(1 for v in result.values() if v), engine)
    return result
