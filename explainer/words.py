"""Voice preparation for the Shorts: tighter pauses, a little faster, and the moment every word is spoken.

prepare(voice_dir, segments, speed) → [{"id", "audio" (float32 mono 48 kHz), "seconds",
                                        "words": [(text, start, end), ...], "sentences": [start, ...]}]

Word times come from the audio itself: the pauses in the recording are matched to the punctuation and to how long
each word takes to say (counted in syllables), so no speech recognition is needed.
"""
import json
import re
import subprocess
import wave
from pathlib import Path

import numpy as np

SR = 48000
HOP = 480            # 10 ms
KEEP = 0.24          # a pause longer than this is shortened to it


def read_wav(p):
    with wave.open(str(p)) as w:
        sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
        a = np.frombuffer(w.readframes(n), np.int16).astype(np.float32) / 32768
    if ch > 1:
        a = a.reshape(-1, ch).mean(1)
    if sr != SR:
        x = np.arange(int(len(a) * SR / sr)) * sr / SR
        a = np.interp(x, np.arange(len(a)), a).astype(np.float32)
    return a


def tempo(a, speed):
    """Faster speech at the same pitch (ffmpeg)."""
    if abs(speed - 1) < 1e-3:
        return a
    r = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-af", f"atempo={speed}",
                        "-f", "f32le", "-ar", str(SR), "-ac", "1", "-"], input=a.astype(np.float32).tobytes(), capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.float32).copy()


def loudness(a):
    n = len(a) // HOP
    e = np.sqrt((a[:n * HOP].reshape(n, HOP) ** 2).mean(1) + 1e-12)
    return 20 * np.log10(e)


def silences(a, shortest=0.10):
    """[(start, end)] in seconds, silence inside the clip and at both ends."""
    db = loudness(a)
    quiet = db < max(-52, np.percentile(db, 95) - 31)
    out, i = [], 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            if (j - i) * 0.01 >= shortest:
                out.append((i * 0.01, j * 0.01))
            i = j
        else:
            i += 1
    return out


def tighten(a):
    """Cut dead air: pauses keep KEEP seconds, both ends keep almost nothing. Returns (audio, where): where(t) gives the
    new time of an old one."""
    total, cuts = len(a) / SR, []
    for s, e in silences(a):
        lo = 0.0 if s <= 0.02 else KEEP / 2
        hi = 0.03 if s <= 0.02 else KEEP / 2
        if e >= total - 0.02:
            lo, hi = 0.05, 0.0
        if e - s > lo + hi + 0.02:
            cuts.append((s + lo, e - hi))
    k = int(0.006 * SR)
    pieces, pos = [], 0.0
    for s, e in cuts:
        pieces.append((pos, s)); pos = e
    pieces.append((pos, total))
    pieces = [p for p in pieces if p[1] - p[0] > 0.02]
    out, table = None, []
    for s, e in pieces:
        x = a[int(s * SR):int(e * SR)]
        if out is None:
            out = x; table.append((s, e, 0.0))
        else:                       # 6 ms cross-fade, so the cuts are not heard
            r = np.linspace(0, 1, k, dtype=np.float32)
            table.append((s, e, (len(out) - k) / SR))
            out = np.concatenate([out[:-k], out[-k:] * (1 - r) + x[:k] * r, x[k:]])

    def where(t):
        for s, e, n in table:
            if t < s:
                return n
            if t <= e:
                return n + t - s
        return len(out) / SR
    return out, where


# ------------------------------------------------------------------ how long a word takes to say
ONES = [2, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 3, 1, 2, 2, 2, 2, 3, 2, 2]                # zero ... nineteen
TENS = [0, 0, 2, 2, 2, 2, 2, 3, 2, 2]


def _number(n):
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + (ONES[n % 10] if n % 10 else 0)
    for size, syl in ((10 ** 9, 2), (10 ** 6, 2), (1000, 2), (100, 2)):
        if n >= size:
            return _number(n // size) + syl + (_number(n % size) if n % size else 0)
    return 1


def weight(word):
    """Roughly the number of syllables."""
    w = 0.0
    for part in re.findall(r"[\u0b80-\u0bff]+|[A-Za-z]+|[\d.,:]*\d|[%₹°+×/=]", word):
        if "\u0b80" <= part[0] <= "\u0bff":
            letters = [ch for ch in part if "\u0b85" <= ch <= "\u0bb9"]
            silent = part.count("\u0bcd")
            long_ = sum(part.count(ch) for ch in "ாீூேோைௌஆஈஊஏஓஐ")
            w += len(letters) - 0.62 * silent + 0.22 * long_
        elif part[0].isdigit():
            whole, _, dec = part.replace(",", "").replace(":", ".").partition(".")
            w += _number(int(whole[:12] or 0)) + (1 + sum(ONES[int(d)] for d in re.sub(r"\D", "", dec)) if dec else 0)
        elif part[0] in "%₹°+×/=":
            w += 2
        elif part.isupper() and len(part) <= 4 and part not in ("CAR", "BUS", "AND", "THE", "RAM", "ROM", "BIOS", "PIN", "SIM"):
            w += len(part) * 1.15
        else:
            v = len(re.findall(r"[aeiouy]+", part.lower())) - (1 if re.search(r"[^aeiouyl]e$", part.lower()) and len(part) > 3 else 0)
            w += max(1, v) * 1.05 + 0.10 * max(0, len(part) - 3 * max(1, v))
    return max(0.6, w) + 0.25


def align(a, text):
    """[(word, start, end)] for the words of text in this recording."""
    words = [w for w in text.split() if re.search(r"\w|[\u0b80-\u0bff]", w)]
    total = len(a) / SR
    if not words:
        return []
    ws = np.array([weight(w) for w in words]); cum = np.concatenate([[0], np.cumsum(ws)])
    sil = silences(a)
    head = sil[0][1] if sil and sil[0][0] <= 0.02 else 0.0
    tail = sil[-1][0] if sil and sil[-1][1] >= total - 0.02 else total
    gaps = [g for g in sil if g[0] > head + 0.05 and g[1] < tail - 0.05]
    speech = tail - head - sum(e - s for s, e in gaps)
    rate = speech / cum[-1]                          # seconds per syllable
    strong = [bool(re.search(r"[.!?…:]['\")]*$", w)) and not re.fullmatch(r"\d+[.:]", w) for w in words]
    weak = [bool(re.search(r"[,;—–-]['\")]*$", w)) for w in words]
    n, m = len(words), len(gaps)
    INF = 1e18
    # best[j][k]: pause j sits right after word k
    best = [[INF] * n for _ in range(m + 1)]; back = [[None] * n for _ in range(m + 1)]

    def chunk(t0, k0, t1, k1, skipped):
        """Cost of speaking words k0..k1 (inclusive) between t0 and t1."""
        want = (cum[k1 + 1] - cum[k0]) * rate; have = t1 - t0 - skipped
        c = ((have - want) / (0.16 + 0.16 * want)) ** 2
        return c + sum(2.6 for i in range(k0, k1) if strong[i])          # a full stop in the middle without a pause

    ends = [(tail, tail)]
    pts = gaps + ends
    for j in range(m + 1):
        t1 = pts[j][0]
        ks = range(n) if j < m else [n - 1]
        for k in ks:
            if j < m and k == n - 1:
                continue
            length = pts[j][1] - pts[j][0]
            here = 0.0 if j == m or strong[k] else 0.45 if weak[k] else 1.1 + 5.0 * max(0, length - 0.16)
            c = chunk(head, 0, t1, k, sum(e - s for s, e in gaps[:j])) + 3.0 * sum(min(1.6, (e - s) * 6) for s, e in gaps[:j])
            if c + here < best[j][k]:
                best[j][k], back[j][k] = c + here, None
            for jj in range(j):
                skip = gaps[jj + 1:j]; sk = sum(e - s for s, e in skip); pen = 3.0 * sum(min(1.6, (e - s) * 6) for s, e in skip)
                for kk in range(k):
                    if best[jj][kk] < INF:
                        c = best[jj][kk] + chunk(gaps[jj][1], kk + 1, t1, k, sk) + pen + here
                        if c < best[j][k]:
                            best[j][k], back[j][k] = c, (jj, kk)
    cuts, j, k = [], m, n - 1
    while back[j][k] is not None:
        j, k = back[j][k]; cuts.append((j, k))
    cuts.reverse()
    out, t0, k0 = [], head, 0
    db = loudness(a)
    for t1, k1, nxt in [(gaps[j][0], k, gaps[j][1]) for j, k in cuts] + [(tail, n - 1, total)]:
        inner = [(max(s, t0), min(e, t1)) for s, e in gaps if s >= t0 and e <= t1]     # pauses that fell inside a phrase
        span = t1 - t0 - sum(e - s for s, e in inner); w = cum[k1 + 1] - cum[k0]
        ts = []
        for i in range(k0, k1 + 2):
            u = t0 + span * (cum[min(i, k1 + 1)] - cum[k0]) / w
            for s, e in inner:
                if u > s:
                    u += e - s
            ts.append(u)
        for i in range(1, len(ts) - 1):               # move each word boundary to the quietest moment close by
            lo, hi = max(ts[i - 1] + 0.06, ts[i] - 0.09), min(ts[i + 1] - 0.06, ts[i] + 0.09)
            f = np.arange(int(lo * 100), max(int(lo * 100) + 1, int(hi * 100)))
            f = f[(f >= 0) & (f < len(db))]
            if len(f):
                ts[i] = float(f[np.argmin(db[f] + 60 * np.abs(f * 0.01 - ts[i]))]) * 0.01
        out += [(words[k0 + i], round(ts[i], 3), round(ts[i + 1], 3)) for i in range(k1 - k0 + 1)]
        t0, k0 = nxt, k1 + 1
    return out


def prepare(voice_dir, segments, speed=1.08):
    voice_dir = Path(voice_dir)
    files = {x["id"]: x["file"] for x in json.loads((voice_dir / "timing.json").read_text(encoding="utf-8"))}
    out = []
    for seg in segments:
        raw = read_wav(voice_dir / files[seg["id"]])
        a, where = tighten(raw)
        a = tempo(a, speed)
        ws = [(w, round(where(s) / speed, 3), round(where(e) / speed, 3)) for w, s, e in align(raw, seg["text"])]
        starts = [0.0] + [ws[i + 1][1] for i in range(len(ws) - 1) if re.search(r"[.!?…]['\")]*$", ws[i][0])]
        out.append({"id": seg["id"], "audio": a, "seconds": len(a) / SR, "words": ws, "sentences": starts})
    return out
