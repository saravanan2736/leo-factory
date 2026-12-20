"""Narration with Gemini text-to-speech (free tier, needs GEMINI_API_KEY).

The whole script is spoken in ONE request (plain text only: Gemini TTS reads any instruction aloud,
and the free tier allows only a few requests a day). The audio is then split into one clip per
segment at the pauses nearest to where each segment should end, and every clip is transcribed back
and compared with the script, so skipped or extra words are caught.

usage: python tts_gemini.py <script.json> <voice_name> <out_dir>
"""
import base64
import difflib
import json
import os
import re
import subprocess
import sys
import time
import wave
from pathlib import Path

import requests

API = "https://generativelanguage.googleapis.com/v1beta"
KEY = os.environ.get("GEMINI_API_KEY", "")
H = {"x-goog-api-key": KEY}


def _models(want):
    r = requests.get(f"{API}/models", params={"pageSize": 200}, headers=H, timeout=30)
    r.raise_for_status()
    names = [m["name"].split("/", 1)[1] for m in r.json()["models"]
             if "generateContent" in m.get("supportedGenerationMethods", [])]

    def ver(n):
        m = re.search(r"-(\d+(?:\.\d+)?)-", n)
        return float(m.group(1)) if m else 0.0
    if want == "tts":
        out = [n for n in names if "tts" in n]
        out.sort(key=lambda n: ("pro" in n, "lite" in n, -ver(n)))
    else:
        bad = ("tts", "image", "live", "audio", "embedding", "preview")
        out = [n for n in names if "flash" in n and not any(b in n for b in bad)]
        out.sort(key=lambda n: ("lite" in n, -ver(n)))   # each model has its own free daily quota
    return out


class QuotaError(RuntimeError):
    """This model's free daily quota is used up: waiting won't help today."""


EXHAUSTED = set()
TEXT_MODELS = []


def _post(model, body, tries=6):
    last = ""
    for attempt in range(tries):
        try:
            r = requests.post(f"{API}/models/{model}:generateContent", json=body, headers=H, timeout=300)
            if r.status_code == 200:
                return r.json()
            last = f"{model} HTTP {r.status_code}: {r.text[:160]}"
            if r.status_code == 400:
                break
            if r.status_code in (403, 404):  # model listed but not usable with this key
                raise QuotaError(f"{model}: not available (HTTP {r.status_code})")
            if r.status_code == 429 and ("quota" in r.text.lower() and "per day" in r.text.lower()
                                         or "PerDay" in r.text or attempt >= 1):
                raise QuotaError(f"{model}: daily quota used up")
        except requests.RequestException as e:
            last = f"{model}: {e}"
        print("  ", last)
        time.sleep(min(20 * (attempt + 1), 90))   # 503 "high demand" usually clears in a minute or two
    raise RuntimeError(last)


def ask(body):
    """Text/audio-understanding request: try each free text model until one has quota left."""
    if not TEXT_MODELS:
        TEXT_MODELS.extend(_models("text"))
    for m in TEXT_MODELS:
        if m in EXHAUSTED:
            continue
        try:
            return _post(m, body, tries=4)
        except QuotaError as e:
            print("  ", e, "-> trying the next model")
            EXHAUSTED.add(m)
    raise QuotaError("all Gemini text models are out of free quota for today")


def speak(text, voice, tts_models):
    body = {"contents": [{"parts": [{"text": text}]}],
            "generationConfig": {"responseModalities": ["AUDIO"],
                                 "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}}}
    err, quota = "", True
    for m in tts_models:
        if m in EXHAUSTED:
            continue
        try:
            part = _post(m, body, tries=2)["candidates"][0]["content"]["parts"][0]["inlineData"]
            mime = part.get("mimeType", "")
            rate = int(mime.split("rate=")[1].split(";")[0]) if "rate=" in mime else 24000
            return base64.b64decode(part["data"]), rate
        except QuotaError as e:
            EXHAUSTED.add(m)
            err = str(e)
        except (RuntimeError, KeyError, IndexError) as e:
            err, quota = str(e), False
    if quota:   # every voice model is out of free quota: it comes back after the daily reset
        raise QuotaError("TTS failed: voice quota used up for today: " + err)
    raise RuntimeError("TTS failed: " + err)


def transcribe(wav_path, model=None):
    data = base64.b64encode(Path(wav_path).read_bytes()).decode()
    body = {"contents": [{"parts": [
        {"text": "Transcribe this speech exactly, word for word. It is Tamil mixed with English words. Write Tamil "
                 "in Tamil script and English words in English letters, numbers as digits. Output only the transcript."},
        {"inlineData": {"mimeType": "audio/wav", "data": data}}]}]}
    res = ask(body)
    return "".join(p.get("text", "") for p in res["candidates"][0]["content"]["parts"]).strip()


# The checker writes the same spoken word in different scripts ("piston", "பிஸ்டன்", or all of it in
# English letters), so the raw texts look different even when the audio is perfect. Both sides are reduced
# to a rough sound skeleton (consonant classes, no vowels) before comparing.
_TA = {"க": "k", "ங": "n", "ச": "s", "ஞ": "n", "ட": "t", "ண": "n", "த": "t", "ந": "n", "ப": "p", "ம": "m",
       "ய": "", "ர": "r", "ல": "l", "வ": "v", "ழ": "l", "ள": "l", "ற": "r", "ன": "n", "ஜ": "s", "ஷ": "s",
       "ஸ": "s", "ஹ": "", "ஃ": ""}
_TA.update({c: v for v, cs in {"k": "कखगघक़ख़ग़", "n": "ङञणन", "s": "चछजझशषसज़", "t": "टठडढतथदधड़ढ़",
                               "p": "पफबभफ़", "m": "म", "r": "रऱ", "l": "लळऴ", "v": "व", "": "यह"}.items()
            for c in cs})   # the checker sometimes answers in Hindi letters
_LAT = [("zh", "l"), ("sh", "s"), ("ch", "s"), ("th", "t"), ("dh", "t"), ("ph", "p"), ("ck", "k"),
        ("ng", "n"), ("x", "ks")]
_LAT1 = {"g": "k", "q": "k", "c": "k", "j": "s", "z": "s", "d": "t", "b": "p", "f": "p", "w": "v",
         "y": "", "h": ""}


def _skeleton(s):
    s = s.lower()
    for a, b in _LAT:
        s = s.replace(a, b)
    s = re.sub(r"c(?=[eiy])", "s", s)                     # "cylinder", "pressure" vs "பிரஷர்"
    out = []
    for ch in s:
        if ch in _TA:
            out.append(_TA[ch])
        elif "a" <= ch <= "z":
            out.append("" if ch in "aeiou" else _LAT1.get(ch, ch))
        elif ch.isdigit():
            out.append(ch)
    return re.sub(r"(.)\1+", r"\1", "".join(out))          # double letters count once


def similarity(a, b):
    return difflib.SequenceMatcher(None, _skeleton(a), _skeleton(b), autojunk=False).ratio()


# ------------------------------------------------------------------ audio helpers
def write_wav(path, pcm, rate):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm)


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(path)], capture_output=True, text=True).stdout.strip()
    try:
        return float(out)
    except ValueError:  # empty or broken clip
        return 0.0


def silences(path, min_len=0.18):
    out = subprocess.run(["ffmpeg", "-v", "info", "-i", str(path), "-af", f"silencedetect=noise=-38dB:d={min_len}",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", out)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", out)]
    return list(zip(starts, ends))


def align(wav_path, texts, model=None):
    """Ask Gemini where each part of the script starts in the audio (seconds)."""
    data = base64.b64encode(Path(wav_path).read_bytes()).decode()
    parts = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts))
    body = {"contents": [{"parts": [
        {"text": "This audio is a narration of the numbered script below, read in order. For each part, give the "
                 "time in seconds (with decimals) where that part starts being spoken. Reply with only a JSON list "
                 f"of {len(texts)} numbers.\n\n{parts}"},
        {"inlineData": {"mimeType": "audio/wav", "data": data}}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0}}
    res = ask(body)
    txt = "".join(p.get("text", "") for p in res["candidates"][0]["content"]["parts"])
    starts = [float(x) for x in json.loads(txt)]
    if len(starts) != len(texts):
        raise RuntimeError(f"aligner returned {len(starts)} times for {len(texts)} parts")
    return starts


def plausible(starts, texts, total):
    """Cut points must be in order, inside the audio, and give each part a speaking speed a person could have."""
    b = list(starts) + [total]
    if b[0] > 3 or any(y <= x for x, y in zip(b, b[1:])):
        return False
    return all(6 <= len(t) / (y - x) <= 35 for t, x, y in zip(texts, b, b[1:]))


def proportional(texts, total):
    """Fallback: start times by share of characters (speech speed is fairly even)."""
    n, acc, out = sum(len(t) for t in texts), 0, []
    for t in texts:
        out.append(total * acc / n); acc += len(t)
    return out


def split_points(starts, gaps, window=1.5):
    """Snap each estimated part start to the nearest pause (within the window), keeping order."""
    cuts = []
    for t in starts[1:]:
        near = [g for g in gaps if abs((g[0] + g[1]) / 2 - t) <= window and (not cuts or (g[0] + g[1]) / 2 > cuts[-1])]
        mid = min(near, key=lambda g: abs((g[0] + g[1]) / 2 - t), default=None)
        cuts.append((mid[0] + mid[1]) / 2 if mid else t)
    return cuts


def cut(src, dst, start, end):
    trim = ("silenceremove=start_periods=1:start_threshold=-45dB,areverse,"
            "silenceremove=start_periods=1:start_threshold=-45dB,areverse")
    args = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}"] + (["-to", f"{end:.3f}"] if end else []) + \
           ["-i", str(src), "-af", trim, "-ar", "48000", "-ac", "1", str(dst)]
    subprocess.run(args, check=True)


# ------------------------------------------------------------------ main
def main(script_path, voice, out_dir, min_match=0.8, max_chunk=1400):
    script = json.loads(Path(script_path).read_text(encoding="utf-8"))
    segs = script["segments"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tts, text_model = _models("tts"), _models("text")[0]
    print("TTS models:", tts, "| checker:", text_model)

    # long scripts go in chunks of ~1400 characters (a few requests per video, reliable output)
    chunks, cur = [], []
    for s in segs:
        if cur and sum(len(x["text"]) for x in cur) + len(s["text"]) > max_chunk:
            chunks.append(cur); cur = []
        cur.append(s)
    chunks.append(cur)
    for k, chunk in enumerate(chunks):
        full = out / f"_full{k}.wav"
        pcm, rate = speak("\n\n".join(s["text"] for s in chunk), voice, tts)
        write_wav(full, pcm, rate)
        total = duration(full)
        if len(chunk) == 1:
            cuts = []
        else:
            texts = [s["text"] for s in chunk]
            starts, guessed = None, False
            for _ in range(3):
                try:
                    st = align(full, texts, text_model)
                except QuotaError as e:
                    print("   aligner:", e); break
                except (RuntimeError, ValueError, json.JSONDecodeError) as e:
                    print("   aligner failed:", str(e)[:120]); continue
                if plausible(st, texts, total):
                    starts = st; break
                print("   aligner gave impossible times, asking again:", [round(x, 1) for x in st])
            if starts is None:
                print("   cutting by text length at the nearest pauses instead")
                starts, guessed = proportional(texts, total), True
            cuts = split_points(starts, silences(full), window=3 if guessed else 1.5)
        bounds = [0.0] + cuts + [None]
        print(f"{voice} chunk {k + 1}/{len(chunks)}: {total:.1f}s, split at " + ", ".join(f"{c:.2f}" for c in cuts))
        for i, seg in enumerate(chunk):
            cut(full, out / f"{seg['id']}.wav", bounds[i], bounds[i + 1])
        time.sleep(8)

    # Re-takes cost voice quota (the free daily limit is small), so they are capped per episode, and when the
    # quota runs out the best take so far is kept instead of failing the whole episode.
    retakes = max(4, len(segs) // 3)
    timing, report = [], []
    for seg in segs:
        wav = out / f"{seg['id']}.wav"
        rate_ok = lambda: duration(wav) > 0.5 and 6 <= len(seg["text"]) / duration(wav) <= 35
        if not rate_ok():  # clip length doesn't fit its words: make this part alone
            print(f"[{seg['id']}] clip length {duration(wav):.1f}s doesn't fit its text, re-making it alone")
            pcm, rate = speak(seg["text"], voice, tts)
            write_wav(out / "_part.wav", pcm, rate)
            cut(out / "_part.wav", wav, 0, None)
        best = None   # (score, heard, audio bytes) of the best take so far
        for take in range(3):
            try:
                heard = transcribe(wav, text_model)
            except RuntimeError as e:  # checker busy (503/429): keep the clip, mark it unchecked
                print(f"[{seg['id']}] not checked: {e}")
                heard, score = "", None
                break
            score = similarity(seg["text"], heard)
            print(f"[{seg['id']}] {score:.2f}  heard: {heard}")
            if score < min_match:   # the checker often mishears; a second listen is cheaper than a re-take
                try:
                    again = transcribe(wav, text_model)
                    s2 = similarity(seg["text"], again)
                    print(f"[{seg['id']}] {s2:.2f}  heard again: {again}")
                    if s2 > score:
                        score, heard = s2, again
                except RuntimeError:
                    pass
            if best is None or score > best[0]:
                best = (score, heard, wav.read_bytes())
            if score >= min_match:
                break
            if retakes <= 0 or take == 2:
                print("   keeping the best take (no re-takes left)")
                break
            print(f"   words missing or extra, re-making this part alone (take {take + 2})")
            try:
                pcm, rate = speak(seg["text"], voice, tts)
            except QuotaError as e:
                print(f"   {e}; keeping the best take")
                retakes = 0
                break
            retakes -= 1
            write_wav(out / "_part.wav", pcm, rate)
            cut(out / "_part.wav", wav, 0, None)
        if best is not None and score is not None and best[0] > score:
            wav.write_bytes(best[2])
            score, heard = best[0], best[1]
        timing.append({"id": seg["id"], "file": wav.name, "seconds": round(duration(wav), 3)})
        report.append({"id": seg["id"], "match": None if score is None else round(score, 3), "heard": heard})
        time.sleep(3)
    for f in out.glob("_*.wav"):
        f.unlink()
    (out / "timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    (out / "check.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    bad = [r["id"] for r in report if r["match"] is not None and r["match"] < min_match]
    unchecked = [r["id"] for r in report if r["match"] is None]
    print(voice, "total %.1fs" % sum(t["seconds"] for t in timing), "| below match:", bad or "none",
          "| unchecked:", unchecked or "none")
    return report


if __name__ == "__main__":
    main(*sys.argv[1:4])
