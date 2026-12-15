"""Music and sound effects made with code (numpy + scipy), so every video is free to use.

- make_music(seconds, seed): upbeat electronic background track (kick, clap, hats, bass, pad, pluck)
- engine_rev(seconds, rpm_from, rpm_to): single-cylinder motorcycle engine revving
- sfx(kind): spark, bang, valve, suck, exhaust, whoosh, pop, riser
- duck(music, voice): lower the music while someone is speaking
"""
import numpy as np
from scipy import signal

SR = 48000


# ------------------------------------------------------------------ building blocks
def _t(sec):
    return np.arange(int(sec * SR)) / SR


def _env(n, attack=0.005, decay=0.2, sustain=0.0, release=0.05, hold=None):
    a = max(1, int(attack * SR))
    e = np.ones(n)
    e[:a] = np.linspace(0, 1, a)
    if hold is None:
        k = np.arange(n - a)
        e[a:] = sustain + (1 - sustain) * np.exp(-k / (decay * SR))
    r = min(n, int(release * SR))
    e[-r:] *= np.linspace(1, 0, r)
    return e


def _lp(x, hz, order=2):
    b, a = signal.butter(order, min(hz, SR / 2 - 100) / (SR / 2), "low")
    return signal.lfilter(b, a, x)


def _hp(x, hz, order=2):
    b, a = signal.butter(order, hz / (SR / 2), "high")
    return signal.lfilter(b, a, x)


def _bp(x, lo, hi, order=2):
    b, a = signal.butter(order, [lo / (SR / 2), min(hi, SR / 2 - 100) / (SR / 2)], "band")
    return signal.lfilter(b, a, x)


def _saw(f, t, detune=0.0):
    ph = (f * (1 + detune)) * t
    return 2 * (ph - np.floor(ph + 0.5))


def _reverb(x, seconds=1.2, mix=0.25, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    ir = rng.standard_normal(n) * np.exp(-np.arange(n) / (0.25 * seconds * SR))
    ir = _lp(ir, 6000)
    ir /= np.sqrt((ir ** 2).sum())
    wet = signal.fftconvolve(x, ir)[: len(x)]
    return (1 - mix) * x + mix * wet


def _note(name):
    """'A3' -> Hz"""
    names = {"C": -9, "C#": -8, "D": -7, "D#": -6, "E": -5, "F": -4, "F#": -3, "G": -2, "G#": -1, "A": 0,
             "A#": 1, "B": 2}
    n, octave = name[:-1], int(name[-1])
    return 440.0 * 2 ** ((names[n] + 12 * (octave - 4)) / 12)


def _place(out, x, start):
    s = int(start * SR)
    if s >= len(out):
        return
    e = min(len(out), s + len(x))
    out[s:e] += x[: e - s]


# ------------------------------------------------------------------ music
CHORDS = [("A2", ["A3", "C4", "E4"]), ("F2", ["F3", "A3", "C4"]),
          ("C3", ["C4", "E4", "G4"]), ("G2", ["G3", "B3", "D4"])]


def make_music(seconds, bpm=112, seed=1):
    rng = np.random.default_rng(seed)
    beat = 60 / bpm
    bar = 4 * beat
    n = int((seconds + 2) * SR)
    drums, bass, pad, pluck = (np.zeros(n) for _ in range(4))

    kick = np.sin(2 * np.pi * np.cumsum(np.linspace(130, 42, int(0.32 * SR))) / SR) * _env(int(0.32 * SR), 0.001, 0.09)
    clap = _bp(rng.standard_normal(int(0.2 * SR)), 900, 5000) * _env(int(0.2 * SR), 0.001, 0.045)
    hat = _hp(rng.standard_normal(int(0.05 * SR)), 7000) * _env(int(0.05 * SR), 0.001, 0.012)
    bars = int(np.ceil(seconds / bar)) + 1
    for b in range(bars):
        root, chord = CHORDS[b % 4]
        t0 = b * bar
        intro = b < 1  # first bar: no kick, lighter
        for k in range(4):
            if not intro:
                _place(drums, 0.9 * kick, t0 + k * beat)
            if k in (1, 3) and not intro:
                _place(drums, 0.35 * clap, t0 + k * beat)
        for k in range(8):
            _place(drums, (0.10 if k % 2 else 0.05) * hat, t0 + k * beat / 2)
        # bass: 8th notes, octave jump on the "and" of 4
        for k in range(8):
            f = _note(root) * (2 if k == 7 else 1)
            tt = _t(beat / 2 * 0.9)
            tone = _lp(_saw(f, tt) + 0.5 * np.sin(2 * np.pi * f * tt), 900)
            _place(bass, 0.22 * tone * _env(len(tt), 0.004, 0.18, 0.5, 0.03), t0 + k * beat / 2)
        # pad: whole-bar chord, soft detuned saws
        tt = _t(bar)
        chord_wave = sum(_saw(_note(nm), tt, d) for nm in chord for d in (-0.004, 0.004))
        _place(pad, 0.035 * _lp(chord_wave, 1800) * _env(len(tt), 0.25, 9, 1.0, 0.25), t0)
        # pluck arpeggio: 16ths, chord tones an octave up
        if not intro:
            for k in range(16):
                f = _note(chord[k % 3]) * 2 * (2 if k % 8 == 7 else 1)
                tt = _t(beat / 4)
                tri = 2 * np.abs(_saw(f, tt)) - 1
                _place(pluck, 0.05 * tri * _env(len(tt), 0.002, 0.06), t0 + k * beat / 4)
    mix = drums + bass + pad + _reverb(pluck, 1.0, 0.35)
    mix = _reverb(mix, 0.8, 0.12, seed)
    mix = mix[: int(seconds * SR)]
    fade = int(1.5 * SR)
    mix[-fade:] *= np.linspace(1, 0, fade)
    return (mix / (np.abs(mix).max() + 1e-9) * 0.8).astype(np.float32)


def duck(music, voice, amount=0.75, attack=0.05, release=0.35):
    """Lower the music under speech (sidechain)."""
    n = min(len(music), len(voice))
    env = np.abs(voice[:n])
    env = _lp(env, 8)
    env = env / (env.max() + 1e-9)
    gate = np.clip(env * 6, 0, 1)
    # smooth with different attack/release
    out = np.zeros(n); g = 0.0
    a, r = np.exp(-1 / (attack * SR / 64)), np.exp(-1 / (release * SR / 64))
    for i in range(0, n, 64):
        target = gate[i]
        g = a * g + (1 - a) * target if target > g else r * g + (1 - r) * target
        out[i:i + 64] = g
    m = music.copy()
    m[:n] *= 1 - amount * out
    return m


# ------------------------------------------------------------------ engine and effects
def engine_rev(seconds, rpm_from=1800, rpm_to=6500, seed=2):
    """Single-cylinder 4-stroke: one firing every two revolutions, through an exhaust pipe."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    k = np.clip(t / (seconds * 0.75), 0, 1)
    rpm = rpm_from + (rpm_to - rpm_from) * (k ** 1.6) + 120 * np.sin(2 * np.pi * 1.3 * t)
    fire_hz = rpm / 120.0
    phase = np.cumsum(fire_hz) / SR
    pulses = np.zeros(n)
    idx = np.nonzero(np.diff(np.floor(phase)) > 0)[0]
    pulses[idx] = 0.8 + 0.4 * rng.random(len(idx))
    kernel_len = int(0.03 * SR)
    kernel = rng.standard_normal(kernel_len) * np.exp(-np.arange(kernel_len) / (0.006 * SR))
    kernel += np.exp(-np.arange(kernel_len) / (0.004 * SR)) * 3
    x = signal.fftconvolve(pulses, kernel)[:n]
    body = _bp(x, 60, 400) * 2.2 + _bp(x, 400, 1800) * 0.6        # exhaust resonance
    mech = _hp(rng.standard_normal(n), 2500) * 0.02 * (rpm / rpm_to)  # valve train / chain
    intake = _bp(rng.standard_normal(n), 300, 1200) * 0.04 * (rpm / rpm_to)
    y = _lp(np.tanh(1.6 * (body + mech + intake)), 4500)
    y *= np.minimum(1, t / 0.15) * np.minimum(1, (seconds - t) / 0.4)
    return (0.55 * y / (np.abs(y).max() + 1e-9)).astype(np.float32)


def sfx(kind, seed=3):
    rng = np.random.default_rng(seed)
    if kind == "whoosh":
        n = int(0.5 * SR); x = rng.standard_normal(n)
        sweep = np.linspace(400, 4000, n)
        y = np.zeros(n)
        for i in range(0, n, 2400):  # sweep a band-pass up
            seg = x[i:i + 2400]
            y[i:i + len(seg)] = _bp(seg, sweep[i] * 0.6, sweep[i] * 1.4)
        return 0.5 * y * np.sin(np.linspace(0, np.pi, n)) ** 1.5
    if kind == "riser":
        n = int(0.9 * SR); tt = _t(0.9)
        y = _hp(rng.standard_normal(n), 2000) * np.linspace(0, 1, n) ** 2 * 0.25
        y += 0.08 * np.sin(2 * np.pi * np.cumsum(np.linspace(200, 900, n)) / SR) * np.linspace(0, 1, n)
        return y
    if kind == "pop":
        tt = _t(0.07)
        return 0.18 * np.sin(2 * np.pi * 1300 * tt) * _env(len(tt), 0.001, 0.015)
    if kind == "valve":  # metallic clack
        tt = _t(0.12)
        y = sum(np.sin(2 * np.pi * f * tt) * a for f, a in ((2300, 1), (3700, 0.6), (5200, 0.3)))
        y += _hp(rng.standard_normal(len(tt)), 3000) * 0.6
        return 0.22 * y * _env(len(tt), 0.0005, 0.018)
    if kind == "spark":  # electric crackle
        n = int(0.25 * SR); y = np.zeros(n)
        for s in np.sort(rng.random(14)) * 0.2:
            click = _hp(rng.standard_normal(int(0.004 * SR)), 4000)
            _place(y, click * rng.uniform(0.4, 1.0), s)
        y += 0.05 * np.sin(2 * np.pi * 120 * _t(0.25)) * _env(n, 0.001, 0.08)  # mains-like buzz
        return 0.6 * _reverb(y, 0.4, 0.2)
    if kind == "bang":  # combustion: deep boom + noise, with a room tail
        n = int(1.2 * SR); tt = _t(1.2)
        boom = np.sin(2 * np.pi * np.cumsum(np.linspace(95, 32, n)) / SR) * _env(n, 0.002, 0.22)
        crack = _lp(rng.standard_normal(n), 2500) * _env(n, 0.001, 0.05)
        y = np.tanh(2.2 * (boom + 0.8 * crack))
        return 0.75 * _reverb(y, 1.2, 0.3)
    if kind == "thump":
        n = int(0.4 * SR)
        boom = np.sin(2 * np.pi * np.cumsum(np.linspace(80, 40, n)) / SR) * _env(n, 0.002, 0.08)
        return 0.35 * boom
    if kind == "suck":  # intake: rising filtered air
        n = int(0.9 * SR); x = rng.standard_normal(n)
        y = _bp(x, 250, 1500) * np.sin(np.linspace(0, np.pi, n)) ** 2
        return 0.35 * y
    if kind == "exhaust":  # burnt gas rushing out
        n = int(1.0 * SR); x = rng.standard_normal(n)
        y = _lp(x, 900) * _env(n, 0.02, 0.35) + 0.4 * _bp(x, 80, 250) * _env(n, 0.01, 0.2)
        return 0.6 * y
    raise ValueError(kind)


if __name__ == "__main__":  # quick listen test: writes music + effects to the current folder
    import wave
    import sys

    def save(name, x):
        x = np.clip(x, -1, 1)
        with wave.open(name, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((x * 32767).astype(np.int16).tobytes())

    save("music.wav", make_music(float(sys.argv[1]) if len(sys.argv) > 1 else 20))
    save("engine.wav", engine_rev(6))
    demo = np.zeros(int(8 * SR))
    for i, k in enumerate(["whoosh", "pop", "valve", "spark", "bang", "suck", "exhaust", "riser"]):
        _place(demo, sfx(k), i * 1.0)
    save("sfx.wav", demo)
    print("ok")
