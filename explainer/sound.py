"""Sound for the realistic Shorts: stereo music, designed sound effects and the final mix, all made with code.

mix(voice, starts, cues, seconds, seed) → stereo float32, loudness ready for YouTube (about -14 LUFS, true peak below -1 dB)
"""
import functools

import numpy as np
from scipy import signal

SR = 48000
TAU = 2 * np.pi


def tt(sec):
    return np.arange(int(sec * SR)) / SR


def filt(x, kind, hz, order=2):
    sos = signal.butter(order, hz, kind, fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def decay(n, attack, fall):
    t = np.arange(n) / SR
    return np.clip(t / attack, 0, 1) * np.exp(-np.maximum(0, t - attack) / fall)


def sweep(f0, f1, sec, curve=1.0):
    k = np.linspace(0, 1, int(sec * SR)) ** curve
    return np.sin(TAU * np.cumsum(f0 * (f1 / f0) ** k) / SR)


@functools.lru_cache(None)
def room(sec=1.6, seed=5):
    """A small bright hall, different left and right."""
    r = np.random.default_rng(seed); n = int(sec * SR)
    ir = r.standard_normal((n, 2)) * np.exp(-np.arange(n) / (sec * 0.17 * SR))[:, None]
    ir = signal.sosfilt(signal.butter(2, [220, 6500], "band", fs=SR, output="sos"), ir, axis=0)
    return ir / np.sqrt((ir ** 2).sum(0))


def wet(x, amount, sec=1.6):
    """Mono or stereo → stereo with room sound; the tail is kept."""
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    ir = room(sec); n = len(x) + len(ir) - 1
    w = signal.fftconvolve(x, ir, axes=0)
    out = np.zeros((n, 2)); out[:len(x)] = x
    return out + amount * w


# ------------------------------------------------------------------ effects
@functools.lru_cache(None)
def sfx(kind):
    r = np.random.default_rng(sum(map(ord, kind)))
    noise = lambda s: r.standard_normal(int(s * SR))   # noqa: E731
    if kind in ("impact", "bang"):
        n = int(1.1 * SR); boom = sweep(120, 34, 1.1, 0.45) * decay(n, 0.002, 0.26)
        hit = filt(noise(1.1), "low", 2600) * decay(n, 0.001, 0.035)
        x = np.tanh(1.9 * (boom + (0.8 if kind == "bang" else 0.45) * hit)); g, amt = 0.62, 0.22
    elif kind == "thump":
        n = int(0.4 * SR); x = sweep(110, 42, 0.4, 0.5) * decay(n, 0.002, 0.09); g, amt = 0.55, 0.08
    elif kind in ("whoosh", "suck", "exhaust"):
        s = {"whoosh": 0.62, "suck": 0.9, "exhaust": 0.9}[kind]; n = int(s * SR); y = np.zeros((n, 2)); step = 960
        lo, hi = {"whoosh": (350, 3800), "suck": (300, 1500), "exhaust": (900, 180)}[kind]
        src = r.standard_normal((n + 4 * step, 2)); win = np.hanning(2 * step)[:, None]
        for i in range(0, n - 2 * step, step):      # a band of air that moves up and down
            k = i / n; f = lo * (hi / lo) ** (np.sin(np.pi * k) if kind == "whoosh" else k)
            b = signal.sosfilt(signal.butter(2, [f * 0.6, f * 1.5], "band", fs=SR, output="sos"), src[i:i + 2 * step], axis=0)
            y[i:i + 2 * step] += b * win
        k = np.linspace(0, 1, n)[:, None]; y *= np.sin(np.pi * k) ** 1.6
        pan = np.concatenate([1 - 0.6 * k, 0.4 + 0.6 * k], 1); x = y * pan; g, amt = 0.34, 0.12
    elif kind == "riser":
        s = 0.95; k = np.linspace(0, 1, int(s * SR)); x = (filt(noise(s), "high", 1800) * 0.4 + sweep(180, 1100, s) * 0.3) * k ** 2.4
        x[-400:] *= np.linspace(1, 0, 400); g, amt = 0.30, 0.25
    elif kind in ("tick", "click"):
        n = int(0.09 * SR); f = 2100 if kind == "tick" else 1300
        x = (np.sin(TAU * f * tt(0.09)) * decay(n, 0.0006, 0.010) + 0.5 * filt(noise(0.09), "high", 3500) * decay(n, 0.0003, 0.004)); g, amt = 0.20, 0.06
    elif kind == "pop":
        n = int(0.16 * SR); x = sweep(420, 980, 0.16, 0.5) * decay(n, 0.002, 0.030); g, amt = 0.30, 0.08
    elif kind == "ding":
        n = int(1.5 * SR); t = tt(1.5)
        x = sum(a * np.sin(TAU * f * t) * np.exp(-t / d) for f, a, d in ((1318.5, 1, 0.42), (1975.5, 0.55, 0.30), (2637, 0.35, 0.22), (3951, 0.15, 0.1))) * np.clip(t / 0.002, 0, 1); g, amt = 0.16, 0.35
    elif kind in ("zap", "spark"):
        n = int(0.34 * SR); y = np.zeros(n)
        for s in np.sort(r.random(26)) ** 1.4 * 0.28:
            i = int(s * SR); q = filt(r.standard_normal(220), "high", 3200) * np.exp(-np.arange(220) / 40); y[i:i + 220] += q[:n - i] * r.uniform(0.3, 1)
        x = y + 0.14 * signal.square(TAU * 100 * tt(0.34)[:n]) * decay(n, 0.002, 0.07); g, amt = 0.26, 0.12
    elif kind in ("buzz", "hum"):
        s = 0.9; t = tt(s); x = filt(sum(np.sin(TAU * 100 * h * t) / h for h in (1, 2, 3, 5, 7)), "low", 900) * np.sin(np.pi * np.linspace(0, 1, len(t))) ** 0.6; g, amt = 0.12, 0.05
    elif kind == "rev":
        import audio
        x = filt(audio.engine_rev(2.6, 1500, 6000), "low", 3600); g, amt = 0.42, 0.10
    else:
        return sfx("tick")
    x = np.asarray(x, np.float64); x = x / (np.abs(x).max() + 1e-9) * g
    return wet(x, amt, 1.0).astype(np.float32)


# ------------------------------------------------------------------ music
A4 = 440.0
SCALES = [  # root (semitones from A), chords as steps from the root; calm but moving, documentary style
    (0, [(0, 3, 7, 10), (-4, 0, 3, 7), (3, 7, 10, 14), (-2, 2, 5, 9)]),
    (-2, [(0, 3, 7, 14), (5, 8, 12, 15), (-4, 0, 3, 10), (-2, 2, 5, 12)]),
    (3, [(0, 4, 7, 11), (-3, 0, 4, 7), (5, 9, 12, 16), (-5, -1, 2, 9)]),
    (-4, [(0, 3, 7, 10), (3, 7, 10, 14), (-2, 2, 5, 10), (-4, 0, 3, 7)]),
]


def hz(semi):
    return A4 * 2 ** (semi / 12)


def add(out, x, at, gain=1.0, pan=0.0):
    i = int(at * SR)
    if i < 0:
        x, i = x[-i:], 0
    n = min(len(x), len(out) - i)
    if n <= 0:
        return
    if x.ndim == 1:
        out[i:i + n, 0] += x[:n] * gain * np.sqrt((1 - pan) / 2) * 1.414; out[i:i + n, 1] += x[:n] * gain * np.sqrt((1 + pan) / 2) * 1.414
    else:
        out[i:i + n] += x[:n] * gain


def music(seconds, seed=1):
    """Plucked pattern, warm pad, round bass and a soft beat that comes in after the hook."""
    r = np.random.default_rng(seed); root, chords = SCALES[seed % len(SCALES)]; bpm = (96, 102, 108, 100)[seed % 4]; beat = 60 / bpm; bar = 4 * beat
    n = int((seconds + 3) * SR); pad, bass, pluck, drums = (np.zeros((n, 2)) for _ in range(4)); bars = int(seconds / bar) + 2
    pat = [(0, 1, 2, 3, 2, 1, 3, 2), (0, 2, 1, 3, 0, 2, 3, 1), (0, 1, 3, 2, 3, 1, 2, 1)][int(r.integers(3))]
    t = tt(0.9)

    @functools.lru_cache(None)
    def note(f):      # soft felt / marimba tone
        return (np.sin(TAU * f * t + 1.6 * np.exp(-t / 0.05) * np.sin(TAU * 2 * f * t)) + 0.25 * np.sin(TAU * 3 * f * t) * np.exp(-t / 0.05)) * np.exp(-t / 0.24) * np.clip(t / 0.003, 0, 1)
    kick = sweep(135, 44, 0.30, 0.42) * decay(int(0.30 * SR), 0.002, 0.085)
    snap = filt(r.standard_normal(int(0.16 * SR)), "band", [1400, 5200]) * decay(int(0.16 * SR), 0.001, 0.038)
    hat = filt(r.standard_normal(int(0.05 * SR)), "high", 8000) * decay(int(0.05 * SR), 0.0006, 0.012)
    for b in range(bars):
        ch = chords[b % 4]; t0 = b * bar; full = b >= 1
        q = tt(bar + 0.6); env = np.clip(q / 0.5, 0, 1) * np.clip((bar + 0.6 - q) / 0.6, 0, 1)
        for j, s in enumerate(ch):
            f = hz(root + s - 12)
            for d, p in ((-0.0035, -0.7), (0.0035, 0.7)):
                saw = signal.sawtooth(TAU * f * (1 + d) * q + r.uniform(0, 6))
                add(pad, filt(saw, "low", 850 + 250 * np.sin(b * 0.9)) * env, t0, 0.030, p)
        f = hz(root + ch[0] - 24 - (12 if ch[0] > 2 else 0))
        for at, ln in ((0, 1.4), (1.5, 0.45), (2, 1.2), (3.5, 0.45)) if full else ((0, 3.6),):
            u = tt(beat * ln); add(bass, np.tanh(1.5 * (np.sin(TAU * f * u) + 0.22 * np.sin(TAU * 2 * f * u))) * np.clip(u / 0.006, 0, 1) * np.clip((u[-1] - u) / 0.05, 0, 1) * np.exp(-u / 0.8), t0 + at * beat, 0.19)
        for k in range(8):
            s = ch[pat[k]] + (12 if (b + k) % 7 == 6 else 0)
            add(pluck, note(hz(root + s)), t0 + k * beat / 2, 0.085 * (1.0 if k % 2 == 0 else 0.72), 0.45 * np.sin(k * 1.9 + b))
        if full:
            for at in (0, 1.75, 2.5) if b % 2 else (0, 2.5):
                add(drums, kick, t0 + at * beat, 0.34)
            for at in (1, 3):
                add(drums, snap, t0 + at * beat, 0.10, 0.1)
            for k in range(8):
                add(drums, hat, t0 + k * beat / 2 + (0.012 if k % 2 else 0), 0.030 if k % 2 else 0.018, -0.3 if k % 2 else 0.3)
    x = pad + bass + drums + wet(pluck, 0.30, 1.8)[:n]
    x = signal.sosfilt(signal.butter(2, 32, "high", fs=SR, output="sos"), x, axis=0)[:int(seconds * SR)]
    return (x / (np.abs(x).max() + 1e-9)).astype(np.float32)


# ------------------------------------------------------------------ mix
def loudness(x):
    """Integrated loudness in LUFS (ITU-R BS.1770, gated)."""
    y = signal.lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, 0.73248077421585], x, axis=0)
    y = signal.lfilter([1, -2, 1], [1, -1.99004745483398, 0.99007225036621], y, axis=0)
    w, h = int(0.4 * SR), int(0.1 * SR); c = np.concatenate([np.zeros((1, 2)), np.cumsum(y ** 2, 0)]); i = np.arange(0, max(1, len(y) - w), h)
    p = ((c[np.minimum(i + w, len(y))] - c[i]) / w).sum(1); lk = -0.691 + 10 * np.log10(p + 1e-12); g = p[lk > -70]
    if not len(g):
        return -70.0
    g2 = p[lk > max(-70, -0.691 + 10 * np.log10(g.mean()) - 10)]
    return float(-0.691 + 10 * np.log10(g2.mean()))


def follow(x, attack, release, hop=240):
    """Smooth level of a mono signal, one value per hop."""
    e = np.sqrt(np.add.reduceat(x ** 2, np.arange(0, len(x), hop)) / hop); a, b = np.exp(-hop / SR / attack), np.exp(-hop / SR / release); out, g = np.empty_like(e), 0.0
    for i, v in enumerate(e):
        g = (a if v > g else b) * g + (1 - (a if v > g else b)) * v; out[i] = g
    return out


def spread(g, n, hop=240):
    return np.interp(np.arange(n), np.arange(len(g)) * hop + hop / 2, g)


def polish(v):
    """Voice: no rumble, a little warmth and clarity, even level."""
    v = filt(v.astype(np.float64), "high", 75)
    v = v + 0.16 * filt(v, "band", [140, 260], 1) + 0.24 * filt(v, "band", [2600, 6500], 1)
    v /= np.sqrt((v[np.abs(v) > 0.02] ** 2).mean() + 1e-9) / 0.14
    lv = 20 * np.log10(follow(v, 0.006, 0.12) + 1e-6); cut = np.maximum(0, lv + 19) * (1 - 1 / 2.6)
    return np.tanh(v * 10 ** (-spread(cut, len(v)) / 20) * 1.05)


def limiter(x, top=0.72):
    """Turns loud moments down a little before they arrive, so nothing is ever cut off (which would crackle)."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    hop = 48; pk = np.maximum.reduceat(np.abs(x).max(1), np.arange(0, len(x), hop))
    g = uniform_filter1d(minimum_filter1d(np.minimum(1, top / (pk + 1e-9)), 13), 11, mode="nearest")      # 6 ms ahead and behind
    return np.clip(x * spread(g, len(x), hop)[:, None], -0.8, 0.8)


def mix(voices, cues, seconds, seed=1, music_gain=0.16):
    """voices = [(start, mono audio)], cues = [(time, kind, gain)]."""
    n = int(seconds * SR); v = np.zeros(n)
    for at, a in voices:
        i = int(at * SR); k = min(len(a), n - i); v[i:i + k] += a[:k]
    v = polish(v); fx = np.zeros((n, 2)); last = {}
    for at, kind, g in sorted(cues):
        if at - last.get(kind, -9) < 0.06:
            continue
        last[kind] = at; add(fx, sfx(kind), at, (0.45 if at < 0.05 else 0.75) * g)      # gentler on the very first frame
    m = music(seconds, seed); lv = spread(follow(v, 0.03, 0.35), n); duck = 1 - 0.55 * np.clip(lv / 0.09, 0, 1)
    m = m * (music_gain * 2.0 * duck)[:, None]; k = int(0.45 * SR); m[-k:] *= np.linspace(1, 0, k)[:, None]
    fx *= (1 - 0.35 * np.clip(lv / 0.09, 0, 1))[:, None]
    x = np.stack([v, v], 1) + m + fx
    for _ in range(2):
        x = limiter(x * 10 ** ((-14 - loudness(x)) / 20))
    k = int(0.03 * SR); x[-k:] *= np.linspace(1, 0, k)[:, None]
    return x.astype(np.float32)
