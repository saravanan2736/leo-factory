"""One Short, start to finish: script + voice + library of realistic 3D clips → vertical video 1080 x 1920, 60 fps.

    python reel.py <script.json> <voice_dir> <out.mp4> --short id1,id2,...  [--jobs 4] [--fps 60] [--scale 1]
    python reel.py <script.json> <voice_dir> <out.png> --short ... --sheet 20     contact sheet of 20 moments
    python reel.py <script.json> <voice_dir> <out.jpg> --short ... --at 3.2       one frame

stage.py = the look, reel_scenes.py = the scenes, words.py = voice timing, sound.py = music, effects and mix.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import wave
import zlib
from pathlib import Path

import cairo
import numpy as np

import reel_scenes as R
import stage as S
import words as V

GAP, TAIL = 0.10, 0.62          # silence between two scenes, and after the last word
SPEED = 1.08                    # the voice, a little faster than recorded


# ------------------------------------------------------------------ plan
def names_in(seg):
    """Objects a segment shows, in the order they are named."""
    out = []

    def add(v):
        if isinstance(v, str) and re.fullmatch(r"[a-z][a-z0-9_ ]*", v):
            out.append(v)
    for v in seg.get("nodes") or []:
        add(v)
    for k in ("node", "load", "center"):
        add(seg.get(k))
    for k in ("left", "right"):
        if isinstance(seg.get(k), dict):
            add(seg[k].get("node"))
    for k in ("steps", "bodies"):
        for v in seg.get(k) or []:
            if isinstance(v, dict):
                add(v.get("node"))
    for v in seg.get("items") or []:
        if isinstance(v, (list, tuple)) and v:
            add(v[0])
    return out


def hero(segs, script, fmt):
    """The object this Short is about: named most often, early names count more."""
    score = {}
    for i, s in enumerate(segs):
        for j, n in enumerate(names_in(s)):
            if S.clip(n):
                k = S.ALIAS.get(n, n); score[k] = score.get(k, 0) + 1.0 / (1 + 0.35 * j) + (0.8 if i == 0 and j == 0 else 0)
    text = " ".join(str(script.get(k) or "") for k in ("short_title", "title")).lower()
    for pat, kind in R.KEYS:
        if re.search(pat, text) and S.clip(kind):
            kind = R.for_engine(kind) if fmt == "engine" else kind; score[kind] = score.get(kind, 0) + 1.2; break
    if score:
        return max(score, key=score.get)
    return {"engine": "eng_run", "pc": "cpu"}.get(fmt, "bulb")


def topic(script):
    """The library object the whole episode is about, if there is one."""
    for f in ("short_title", "title"):
        t = str(script.get(f) or "").lower()
        hits = [(m.start(), kind) for pat, kind in R.KEYS if (m := re.search(pat, t)) and S.exact(kind)]
        if hits:
            return min(hits, key=lambda h: h[0])[1]
    return None


SIGNS = dict(zip("ாிீுூெேைொோௌ", "ஆஇஈஉஊஎஏஐஒஓஔ"))


def readable(w):
    """A Tamil vowel sign with no letter before it (Earth-ோட) shows as a broken dotted circle: write the full vowel."""
    return re.sub(r"(^|[^\u0b80-\u0bff])([ாிீுூெேைொோௌ])", lambda m: m.group(1) + SIGNS[m.group(2)], w)


def plan(script, voice_dir, ids):
    by = {s["id"]: s for s in script["segments"]}; segs = [dict(by[i]) for i in ids]
    fmt = script.get("format") if script.get("format") in ("pc", "world") else "engine"
    seed = zlib.crc32("|".join(ids).encode())
    mood = {"pc": ("blue", "violet", "teal"), "world": ("teal", "amber", "blue", "green", "violet"), "engine": ("steel", "red", "amber")}[fmt]
    studio, acc, acc2 = S.MOODS[mood[seed % len(mood)]]
    voice = V.prepare(voice_dir, segs, SPEED * float(script.get("voice_speed") or 1)); t = 0.0
    for i, (s, v) in enumerate(zip(segs, voice)):
        s.update(index=i, start=round(t, 4), talk=v["seconds"], words=[(readable(w), *t2) for w, *t2 in v["words"]], sentences=v["sentences"], audio=v["audio"])
        s["dur"] = v["seconds"] + (TAIL if i == len(segs) - 1 else GAP); s["chunks"] = S.caption_chunks(s["words"]); t += s["dur"]
    closeups(segs, fmt)
    return {"segs": segs, "seconds": t, "format": fmt, "studio": studio, "accent": acc, "accent2": acc2, "seed": seed, "cues": {}, "hero": hero(segs, script, fmt), "topic": topic(script), "said": " ".join(str(q.get("text") or "") for q in segs).lower()}


DOWN = 55                       # everything sits this much lower: YouTube hides the top edge, and the lower third is not empty
CLOSE = 1.5                     # length of a close-up


def closeups(segs, fmt="world"):
    """When the narrator names a thing that is not on screen, cut to it for a moment: [(start, end, object)] per segment.
    Only in scenes that would otherwise stay on one picture for long."""
    seen = set()
    for i, s in enumerate(segs):
        s["close"] = []; own = {S.ALIAS.get(n, n) for n in names_in(s)}; end = s["talk"] - (2.4 if i == len(segs) - 1 else 0.9)
        if s["scene"] not in ("part", "tip", "stat", "gauge", "wave", "layers", "particles", "myth", "forces", "cooling", "crank", "timeline") or s["dur"] < 5:
            continue
        ws, after = s["words"], (2.6 if s["scene"] == "myth" else 1.5)
        for k, (w, a, b) in enumerate(ws):
            if a < after or a + CLOSE > end or len(s["close"]) >= (2 if s["dur"] > 9 else 1):
                continue
            text = (w + " " + (ws[k + 1][0] if k + 1 < len(ws) else "")).lower()
            kind = next((q for pat, q in R.KEYS if (m := re.search(pat, text)) and m.start() < len(w)), None)
            kind = R.for_engine(kind) if fmt == "engine" else kind
            if kind and kind not in own and kind not in seen and S.exact(kind):
                s["close"].append((round(a - 0.05, 3), round(a - 0.05 + CLOSE, 3), kind)); seen.add(kind); after = a + CLOSE + 2.0


# ------------------------------------------------------------------ one picture
def content(c, sh, i, lt):
    seg = sh["segs"][i]; x = R.X(seg, lt, seg["start"] + lt, sh); last = i == len(sh["segs"]) - 1
    near = next((q for q in seg["close"] if q[0] <= lt < q[1]), None)
    c.translate(0, DOWN); c.save()
    if near:
        R.closeup(c, x, near[2], lt - near[0], near[1] - near[0]); x.cue(f"close{near[0]}", "whoosh", max(0, near[0] - 0.22), 0.55)
    else:
        R.draw(c, x)
    c.restore()
    left = seg["dur"] - lt; sub = seg["dur"] - 2.3 if last else None
    if not getattr(R, "OWN_TITLE", lambda x: False)(x) and (not last or lt < sub):
        S.title(c, seg.get("caption"), lt + (0.9 if i == 0 else 0.06), sh["accent"], (sub - lt) if last else left)
    S.brand(c)
    S.captions(c, seg["words"], seg["chunks"], lt, sh["accent"])
    if last and lt >= sub:
        S.subscribe(c, lt - sub, sh["accent"]); x.cue("press", "click", sub + 0.80, 0.9); x.cue("bell", "ding", sub + 0.95, 0.6)


def smear(c, src, kind, p, way):
    """The frame src on its way out (way=1) or in (way=-1): zoomed or thrown sideways, with motion blur. p = 0..1, 1 = fastest."""
    n = 7; c.save(); c.set_source_rgb(0, 0, 0); c.paint()
    for k in range(n):
        q = p * (1 - 0.16 * k * p) if p > 0 else 0
        c.save()
        if kind == "zoom":
            z = 1 + 0.75 * q ** 2 if way == 1 else 1 + 0.42 * q ** 2
            c.translate(S.W / 2, 800); c.scale(z, z); c.translate(-S.W / 2, -800); c.set_source_surface(src, 0, 0)
        else:
            d = -way * q ** 2 * (620 if kind == "left" else -620)
            c.translate(d, 0); c.set_source_surface(src, 0, 0); c.get_source().set_extend(cairo.EXTEND_REFLECT)
        c.get_source().set_filter(cairo.FILTER_BILINEAR); c.paint_with_alpha(1.0 / (k + 1)); c.restore()
    c.restore()


CUT = 0.13


def frame(sh, t, surf=None):
    """The picture at time t."""
    surf = surf or cairo.ImageSurface(cairo.FORMAT_ARGB32, S.W, S.H); c = cairo.Context(surf); segs = sh["segs"]
    i = max(k for k, s in enumerate(segs) if t >= s["start"] - 1e-6); lt = t - segs[i]["start"]; left = segs[i]["dur"] - lt
    kinds = ("zoom", "left", "zoom", "right"); p, way, kind = 0.0, 1, "zoom"
    if left < CUT and i < len(segs) - 1:
        p, way, kind = 1 - left / CUT, 1, kinds[i % 4]
    elif lt < CUT * 1.5 and i:
        p, way, kind = 1 - lt / (CUT * 1.5), -1, kinds[(i - 1) % 4]
    if p > 0.02:
        tmp = cairo.ImageSurface(cairo.FORMAT_ARGB32, S.W, S.H); content(cairo.Context(tmp), sh, i, lt); smear(c, tmp, kind, p, way)
        c.set_operator(cairo.OPERATOR_ADD); v = 0.16 * p ** 2; c.set_source_rgb(v, v, v * 1.05); c.paint(); c.set_operator(cairo.OPERATOR_OVER)
        if way == 1:
            sh["cues"][(i, "cut")] = (round(segs[i]["start"] + segs[i]["dur"] - 0.24, 3), "whoosh", 0.8)
    else:
        content(c, sh, i, lt)
    surf.flush()
    return surf


# ------------------------------------------------------------------ video
def pixels(surf):
    return np.ndarray((S.H, S.W, 4), np.uint8, surf.get_data(), strides=(surf.get_stride(), 4, 1))


def worker(a, sh):
    """Frames a.first .. a.last-1 → one piece of video, plus the sounds that belong to them."""
    vf = (f"scale={int(S.W * a.scale) // 2 * 2}:{int(S.H * a.scale) // 2 * 2}:flags=bicubic:" if a.scale != 1 else "scale=") + "out_color_matrix=bt709:out_range=tv,format=yuv420p"
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr0", "-s", f"{S.W}x{S.H}", "-r", str(a.fps), "-i", "-", "-vf", vf,
                          "-c:v", "libx264", "-preset", "veryfast" if a.scale != 1 else "medium", "-crf", "17", "-threads", "2", "-g", str(a.fps), "-colorspace", "bt709",
                          "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", a.out], stdin=subprocess.PIPE)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, S.W, S.H)
    for f in range(a.first, a.last):
        frame(sh, f / a.fps, surf); p.stdin.write(pixels(surf).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg failed")
    Path(a.out + ".json").write_text(json.dumps([[*k, *v] for k, v in sh["cues"].items()]))


def write_wav(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(48000); w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def make(a, sh, argv):
    import sound
    t0 = time.time(); n = int(round(sh["seconds"] * a.fps)); jobs = min(a.jobs, max(1, n // 60)); parts = jobs * 3
    edges = [round(n * k / parts) for k in range(parts + 1)]
    with tempfile.TemporaryDirectory() as d:
        todo = [(edges[k], edges[k + 1], str(Path(d) / f"{k:03d}.mp4")) for k in range(parts)]; run = []; pend = list(todo)
        while pend or run:
            while pend and len(run) < jobs:
                f0, f1, o = pend.pop(0)
                run.append(subprocess.Popen([sys.executable, __file__, *argv, "--first", str(f0), "--last", str(f1), "--piece", o]))
            time.sleep(0.2)
            for p in list(run):
                if p.poll() is not None:
                    run.remove(p)
                    if p.returncode:
                        [q.kill() for q in run]; raise RuntimeError(f"a part of the video failed ({p.returncode})")
        cues = {}
        for _, _, o in todo:
            for i, key, at, kind, g in json.loads(Path(o + ".json").read_text()):
                cues[(i, key)] = (at, kind, g)
        x = sound.mix([(s["start"], s["audio"]) for s in sh["segs"]], [v for v in cues.values() if 0 <= v[0] < sh["seconds"]], n / a.fps, sh["seed"])
        write_wav(Path(d) / "mix.wav", x); (Path(d) / "list.txt").write_text("".join(f"file '{Path(o).name}'\n" for _, _, o in todo))
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(Path(d) / "list.txt"), "-i", str(Path(d) / "mix.wav"), "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
                        "-movflags", "+faststart", "-shortest", a.out], check=True)
    print(f"{Path(a.out).name}: {sh['seconds']:.1f}s video, {n} frames, made in {time.time() - t0:.0f}s with {jobs} workers, hero {sh['hero']}, {len(cues)} sounds", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("script"); ap.add_argument("voice"); ap.add_argument("out"); ap.add_argument("--short", required=True)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4); ap.add_argument("--fps", type=int, default=60); ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--sheet", type=int); ap.add_argument("--at", type=float); ap.add_argument("--first", type=int); ap.add_argument("--last", type=int); ap.add_argument("--piece")
    a = ap.parse_args(); script = json.loads(Path(a.script).read_text(encoding="utf-8")); sh = plan(script, a.voice, a.short.split(","))
    if a.piece:
        a.out = a.piece; worker(a, sh); return
    if a.at is not None or a.sheet:
        from PIL import Image
        ts = [a.at] if a.at is not None else [sh["seconds"] * (k + 0.5) / a.sheet for k in range(a.sheet)]; w = S.W if a.at is not None else 270; h = w * S.H // S.W; cols = min(10, len(ts))
        im = Image.new("RGB", (w * cols, h * math.ceil(len(ts) / cols)))
        for k, t in enumerate(ts):
            f = Image.fromarray(pixels(frame(sh, t))[..., 2::-1].copy()); im.paste(f.resize((w, h), Image.LANCZOS), (k % cols * w, k // cols * h))
        im.save(a.out, quality=92); print(f"{sh['seconds']:.1f}s, hero {sh['hero']}, scenes {[s['scene'] for s in sh['segs']]}"); return
    make(a, sh, [x for x in sys.argv[1:]])


if __name__ == "__main__":
    main()
