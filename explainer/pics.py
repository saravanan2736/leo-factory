"""Picture explainer: any topic, told over AI images with slow camera moves, captions, bullet cards,
big numbers and side-by-side comparisons. Long video 1920x1080, or a vertical Short with --short.

Each segment of script.json has "scene" (hook, image, points, stat, compare, question, outro), "caption",
"text" (narration) and "images" (English prompts). The images are made beforehand (images.py) as
<images_dir>/<segment id>_<n>_L.jpg (landscape) and _P.jpg (portrait, only for segments used in Shorts).

    python pics.py <script.json> <voice_dir> <images_dir> <out.mp4> [--short id1,id2,...]
    python pics.py <script.json> <voice_dir> <images_dir> <out_dir> --frames seg:0.5 ... [--short ...]
"""
import json
import math
import subprocess
import sys
import wave
from pathlib import Path

import cairo
import numpy as np
from PIL import Image, ImageFilter

import audio
import engine_long as el
import engine_short as es
from engine_short import ACCENT, FPS, SR, font, pop, rrect, text_center

WHITE, SOFT = (1, 1, 1), (0.78, 0.84, 0.92)
W, H = 1920, 1080
PORTRAIT = False
XFADE = 0.35          # cross-fade between segments (seconds)


def set_portrait():
    global PORTRAIT, W, H
    el.set_portrait()
    PORTRAIT, W, H = True, 1080, 1920


# ------------------------------------------------------------------ images
class Pics:
    """Loads each picture once, scaled to cover the frame with room for the camera move."""
    def __init__(self, folder):
        self.folder, self.cache = Path(folder), {}

    def _load(self, path, blur):
        img = Image.open(path).convert("RGB")
        k = max(W / img.width, H / img.height) * 1.18
        img = img.resize((max(W, round(img.width * k)), max(H, round(img.height * k))), Image.LANCZOS)
        if blur:
            img = img.filter(ImageFilter.GaussianBlur(28))
        a = np.asarray(img.convert("RGBA"))[:, :, [2, 1, 0, 3]].copy()   # → BGRA for cairo
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, img.width, img.height)
        buf = np.ndarray((img.height, surf.get_stride()), np.uint8, surf.get_data())
        buf[:, :img.width * 4] = a.reshape(img.height, -1)
        surf.mark_dirty()
        return surf

    def get(self, sid, n=0, blur=False):
        key = (sid, n, blur)
        if key not in self.cache:
            suf = "P" if PORTRAIT else "L"
            cands = [self.folder / f"{sid}_{n}_{suf}.jpg", self.folder / f"{sid}_0_{suf}.jpg",
                     self.folder / f"{sid}_{n}_L.jpg", self.folder / f"{sid}_0_L.jpg"]
            path = next((p for p in cands if p.exists()), None)
            self.cache[key] = self._load(path, blur) if path else None
            if len(self.cache) > 24:  # keep memory small: drop the oldest
                self.cache.pop(next(iter(self.cache)))
        return self.cache[key]


MOVES = ["in", "out", "left", "right", "in", "up"]


def ken_burns(c, surf, frac, move, box=None, alpha=1.0):
    """Paint the picture to fill box (x, y, w, h) with a slow zoom or pan."""
    x, y, w, h = box or (0, 0, W, H)
    if surf is None:
        c.set_source_rgb(0.08, 0.1, 0.13); c.rectangle(x, y, w, h); c.fill()
        return
    e = 0.5 - 0.5 * math.cos(math.pi * min(max(frac, 0), 1))   # ease in-out
    base = max(w / surf.get_width(), h / surf.get_height())
    z = {"in": 1.0 + 0.13 * e, "out": 1.13 - 0.13 * e}.get(move, 1.08)
    s = base * z
    room_x, room_y = surf.get_width() * s - w, surf.get_height() * s - h
    if move == "left":
        ox = -room_x * (0.15 + 0.7 * e)
    elif move == "right":
        ox = -room_x * (0.85 - 0.7 * e)
    else:
        ox = -room_x / 2
    oy = -room_y * (0.75 - 0.5 * e) if move == "up" else -room_y / 2
    c.save()
    c.rectangle(x, y, w, h); c.clip()
    c.translate(x + ox, y + oy); c.scale(s, s)
    c.set_source_surface(surf, 0, 0)
    c.get_source().set_filter(cairo.FILTER_GOOD)
    c.paint_with_alpha(alpha)
    c.restore()


def shade(c, y0, y1, a0, a1):
    g = cairo.LinearGradient(0, y0, 0, y1)
    g.add_color_stop_rgba(0, 0.0, 0.01, 0.02, a0); g.add_color_stop_rgba(1, 0.0, 0.01, 0.02, a1)
    c.set_source(g); c.rectangle(0, min(y0, y1), W, abs(y1 - y0)); c.fill()


def dim(c, a):
    c.set_source_rgba(0.0, 0.01, 0.02, a); c.paint()


def wrap(c, s, size, maxw, bold=True):
    font(c, size, bold)
    lines, cur = [], ""
    for word in s.split():
        t = (cur + " " + word).strip()
        if cur and c.text_extents(t).x_advance > maxw:
            lines.append(cur); cur = word
        else:
            cur = t
    return lines + ([cur] if cur else [])


def text_block(c, s, x, y, size, maxw, rgb=WHITE, alpha=1.0, bold=True, center=True, gap=1.18):
    lines = wrap(c, s, size, maxw, bold)
    y0 = y - (len(lines) - 1) * size * gap / 2 if center else y
    for i, ln in enumerate(lines):
        yy = y0 + i * size * gap
        if center:
            text_center(c, ln, x, yy, size, rgb, alpha, bold, shadow=True)
        else:
            font(c, size, bold)
            c.set_source_rgba(0, 0, 0, 0.6 * alpha); c.move_to(x + 2, yy + 3); es.show(c, ln)
            c.set_source_rgba(*rgb, alpha); c.move_to(x, yy); es.show(c, ln)
    return len(lines)


def caption(c, seg, lt):
    """Title at the top (same look as the engine videos)."""
    if PORTRAIT:
        shade(c, 0, 470, 0.85, 0.0)
    el.caption(c, seg.get("caption", ""), lt, seg.get("sub"))


# ------------------------------------------------------------------ scenes
class Ctx(el.Ctx):
    pass


def pic_index(x):
    """Which of the segment's images is on screen, and how far through it we are."""
    n = max(1, len(x.seg.get("images") or [None]))
    k = min(int(x.frac * n), n - 1)
    return k, x.frac * n - k


def scene_bg(c, x, pics, blur=False):
    k, f = pic_index(x)
    move = x.seg.get("move") or MOVES[(hash(x.seg["id"]) + k) % len(MOVES)]
    ken_burns(c, pics.get(x.seg["id"], k, blur), f, move)
    if k > 0 and f * x.dur / max(1, len(x.seg.get("images"))) < XFADE:   # cross-fade between its own images
        a = 1 - f * x.dur / len(x.seg["images"]) / XFADE
        ken_burns(c, pics.get(x.seg["id"], k - 1, blur), 1.0, move, alpha=a)


def scene_hook(c, x, pics):
    scene_bg(c, x, pics)
    shade(c, H * 0.45, H, 0.0, 0.9)
    k = pop(x.lt - 0.15, 0.3)
    if k > 0:
        x.once("t", "whoosh", at_time=0.15)
        size = 118 if not PORTRAIT else 104
        y = H - (300 if not PORTRAIT else 640)
        c.save(); c.translate(W / 2, y); s = 1.25 - 0.25 * min(k, 1); c.scale(s, s); c.translate(-W / 2, -y)
        n = text_block(c, x.seg.get("caption", ""), W / 2, y, size, W - 200, WHITE, min(1, k * 1.4))
        c.restore()
        if x.seg.get("sub"):
            text_block(c, x.seg["sub"], W / 2, y + n * size * 0.62 + 50, 46, W - 240, ACCENT, min(1, k), bold=False)


def scene_image(c, x, pics):
    scene_bg(c, x, pics)
    shade(c, 0, 260 if not PORTRAIT else 0, 0.8, 0.0)
    caption(c, x.seg, x.lt)
    if x.seg.get("label"):  # small tag near the bottom
        a = pop(x.lt - 0.8)
        if a > 0:
            font(c, 40); w = c.text_extents(x.seg["label"]).x_advance + 60
            yy = H - (150 if not PORTRAIT else 520)
            rrect(c, W / 2 - w / 2, yy - 45, w, 80, 40); c.set_source_rgba(0.02, 0.03, 0.05, 0.75 * min(a, 1)); c.fill()
            text_center(c, x.seg["label"], W / 2, yy - 5, 40, ACCENT, min(a, 1))


def scene_points(c, x, pics):
    items = (x.seg.get("points") or [])[:4]
    step = x.dur * 0.62 / max(1, len(items))
    if not PORTRAIT:
        scene_bg(c, x, pics)
        g = cairo.LinearGradient(W * 0.42, 0, W * 0.62, 0)
        g.add_color_stop_rgba(0, 0, 0.01, 0.02, 0); g.add_color_stop_rgba(1, 0, 0.01, 0.02, 0.88)
        c.set_source(g); c.rectangle(0, 0, W, H); c.fill()
        caption(c, x.seg, x.lt)
        px, py, size, gap, maxw = 1150, 380, 44, 0, 680
    else:
        scene_bg(c, x, pics)
        shade(c, H * 0.45, H * 0.62, 0.0, 0.88); c.set_source_rgba(0, 0.01, 0.02, 0.88)
        c.rectangle(0, H * 0.62, W, H); c.fill()
        caption(c, x.seg, x.lt)
        px, py, size, gap, maxw = es.SAFE[0] + 10, 1230, 46, 0, es.SAFE[2] - es.SAFE[0] - 60
    y = py
    for i, s in enumerate(items):
        a = pop(x.lt - 0.5 - i * step, 0.3)
        if a <= 0:
            break
        x.once(f"p{i}", "pop", at_time=0.5 + i * step)
        k = min(a, 1)
        c.set_source_rgba(*ACCENT, k); c.arc(px + 14, y - size * 0.34, 11, 0, 2 * math.pi); c.fill()
        n = len(wrap(c, s, size, maxw))
        c.save(); c.translate(-24 * (1 - k), 0)
        text_block(c, s, px + 48, y, size, maxw, WHITE, k, bold=False, center=False)
        c.restore()
        y += n * size * 1.18 + 38


def scene_stat(c, x, pics):
    scene_bg(c, x, pics, blur=True)
    dim(c, 0.55)
    a = min(1, x.lt / 0.3)
    cy = H / 2 - (40 if not PORTRAIT else 120)
    text_block(c, x.seg.get("caption", ""), W / 2, cy - (250 if not PORTRAIT else 330), 64, W - 240, WHITE, a)
    k = pop(x.lt - 0.35, 0.35)
    if k > 0:
        x.once("n", "thump", at_time=0.35)
        s = 0.6 + 0.4 * min(k, 1)
        c.save(); c.translate(W / 2, cy); c.scale(s, s)
        font(c, 220 if not PORTRAIT else 190)
        size = (220 if not PORTRAIT else 190) * min(1, (W - 160) / max(1, c.text_extents(x.seg.get("stat", "")).x_advance))
        text_center(c, x.seg.get("stat", ""), 0, 0, size, ACCENT, min(1, k), shadow=True)
        c.restore()
    if x.seg.get("sub"):
        text_block(c, x.seg["sub"], W / 2, cy + (190 if not PORTRAIT else 230), 48, W - 260, SOFT, clamp(x.lt - 0.9),
                   bold=False)


def scene_compare(c, x, pics):
    labels = x.seg.get("labels") or ["", ""]
    for i in range(2):
        box = (i * W / 2, 0, W / 2, H) if not PORTRAIT else (0, i * H / 2, W, H / 2)
        ken_burns(c, pics.get(x.seg["id"], i), x.frac, "in" if i == 0 else "out", box)
    c.set_source_rgba(0.02, 0.03, 0.05, 1)
    if not PORTRAIT:
        c.rectangle(W / 2 - 4, 0, 8, H)
    else:
        c.rectangle(0, H / 2 - 4, W, 8)
    c.fill()
    shade(c, 0, 260 if not PORTRAIT else 0, 0.8, 0.0)
    caption(c, x.seg, x.lt)
    for i, lab in enumerate(labels[:2]):
        a = pop(x.lt - 0.5 - i * 0.6)
        if a <= 0:
            continue
        x.once(f"l{i}", "pop", at_time=0.5 + i * 0.6)
        if not PORTRAIT:
            cx, cy = W / 4 + i * W / 2, H - 120
        else:
            cx, cy = W / 2, (H / 2 - 120) if i == 0 else (H - 560)   # bottom one above the Shorts buttons
        font(c, 50); w = c.text_extents(lab).x_advance + 70
        rrect(c, cx - w / 2, cy - 50, w, 92, 46); c.set_source_rgba(0.02, 0.03, 0.05, 0.8 * min(a, 1)); c.fill()
        text_center(c, lab, cx, cy - 4, 50, ACCENT if i == 0 else (0.45, 0.78, 1.0), min(a, 1))
    k = pop(x.lt - 0.3)
    if k > 0:
        cx, cy = (W / 2, H / 2) if not PORTRAIT else (W / 2, H / 2)
        r = 70 * min(k, 1.1)
        c.arc(cx, cy, r, 0, 2 * math.pi); c.set_source_rgba(*ACCENT, 1); c.fill()
        text_center(c, "VS", cx, cy, 56, (0.03, 0.04, 0.06), min(1, k))


def scene_question(c, x, pics):
    scene_bg(c, x, pics)
    dim(c, 0.6)
    k = pop(x.lt - 0.1, 0.35)
    if k > 0:
        x.once("q", "whoosh", at_time=0.1)
        text_center(c, "?", W / 2, H / 2 - (230 if not PORTRAIT else 330), 220 * min(k, 1.05), ACCENT, min(1, k))
        text_block(c, x.seg.get("caption", ""), W / 2, H / 2 + 40, 80, W - 240, WHITE, min(1, k))
    if x.seg.get("sub"):
        text_block(c, x.seg["sub"], W / 2, H / 2 + 220, 44, W - 280, SOFT, clamp(x.lt - 0.8), bold=False)


def scene_outro(c, x, pics):
    scene_bg(c, x, pics, blur=True)
    dim(c, 0.6)
    if PORTRAIT:
        text_block(c, x.seg.get("caption", ""), W / 2, H / 2, 70, W - 200, WHITE, min(1, x.lt / 0.4))
        return
    el.scene_outro(c, x)


SCENES = {"hook": scene_hook, "image": scene_image, "points": scene_points, "stat": scene_stat,
          "compare": scene_compare, "question": scene_question, "outro": scene_outro}


def clamp(v):
    return max(0.0, min(1.0, v))


# ------------------------------------------------------------------ frames
def draw_seg(c, seg, lt, t, ev, pics):
    x = Ctx(seg, lt, t, ev)
    SCENES.get(seg["scene"], scene_image)(c, x, pics)


def draw_frame(c, tl, t, ev, pics, quiet):
    seg, lt = tl.at(t)
    ev.t = t
    c.set_source_rgb(0, 0, 0); c.paint()
    draw_seg(c, seg, lt, t, ev, pics)
    i = tl.segs.index(seg)
    if i > 0 and lt < XFADE:   # previous segment fades out on top
        prev = tl.segs[i - 1]
        c.push_group()
        draw_seg(c, prev, prev["dur"], t, quiet, pics)
        c.pop_group_to_source()
        c.paint_with_alpha(1 - lt / XFADE)
    el.brand(c)
    if PORTRAIT and t > tl.total - 2.3:   # Shorts end tag pointing to the full video
        a = clamp((t - (tl.total - 2.3)) / 0.25)
        c.set_source_rgba(0.01, 0.015, 0.025, 0.8 * a); c.paint()
        es.bolt_icon(c, es.MIDX, 760, 56, ACCENT, a)
        text_center(c, "FULL VIDEO", es.MIDX, 900, 84, WHITE, a, shadow=True)
        text_center(c, "on Scarf and Bolts", es.MIDX, 990, 46, SOFT, a, bold=False)
        el.text_fit(c, tl.title, es.MIDX, 1070, 40, 800, ACCENT, a)
        ev.once(("endtag", 0), "pop")
    es.finish(c, t)


class Quiet(el.Events):
    """Events sink for the fading-out previous segment (its sounds already played)."""
    def add(self, kind, dt=0.0):
        pass


SFX_GAIN = {"whoosh": 0.55, "pop": 0.5, "thump": 0.7}


def mix_audio(tl, voice_dir, events, out_wav):
    n = int((tl.total + 1) * SR)
    voice, fx = np.zeros(n, np.float32), np.zeros(n, np.float32)

    def add(buf, a, t, g=1.0):
        s = max(0, int(t * SR)); e = min(n, s + len(a)); buf[s:e] += g * a[:e - s]

    for s in tl.segs:
        add(voice, es.read_wav(Path(voice_dir) / s["voice"]), s["start"] + 0.1)
    cache = {}
    for t, kind in events:
        if kind not in cache:
            cache[kind] = audio.sfx(kind).astype(np.float32)
        add(fx, cache[kind], t, SFX_GAIN.get(kind, 0.6))
    music = audio.make_music(tl.total + 0.5)[:n]
    music = np.pad(music, (0, n - len(music)))
    music = audio.duck(music, voice, amount=0.75)
    mix = voice + fx * 0.8 + music * 0.26
    peak = np.abs(mix).max()
    if peak > 0.95:
        mix *= 0.95 / peak
    with wave.open(out_wav, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((mix * 32767).astype(np.int16).tobytes())


def render(script_path, voice_dir, images_dir, out_mp4, only=None):
    script, vd, tl = el.load(script_path, voice_dir, only)
    pics = Pics(images_dir)
    n = int(tl.total * FPS)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    c = cairo.Context(surf)
    ev, quiet = el.Events(), Quiet()
    silent = out_mp4 + ".silent.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
                           "-pix_fmt", "yuv420p", silent], stdin=subprocess.PIPE)
    prev = None
    for i in range(n):
        t = i / FPS
        seg, _ = tl.at(t)
        if seg is not prev and prev is not None:
            ev.t = t; ev.add("whoosh", -0.15)
        prev = seg
        draw_frame(c, tl, t, ev, pics, quiet)
        surf.flush()
        ff.stdin.write(bytes(surf.get_data()))
        if i % (FPS * 20) == 0:
            print(f"  {t:6.1f}s / {tl.total:.1f}s", flush=True)
    ff.stdin.close(); ff.wait()
    mix_audio(tl, vd, ev.list, out_mp4 + ".wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", silent, "-i", out_mp4 + ".wav", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4], check=True)
    Path(silent).unlink(); Path(out_mp4 + ".wav").unlink()
    print(f"{out_mp4}: {tl.total:.1f}s, {n} frames, {len(ev.list)} sound events")


def stills(script_path, voice_dir, images_dir, out_dir, times, only=None):
    script, vd, tl = el.load(script_path, voice_dir, only)
    pics = Pics(images_dir)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    c = cairo.Context(surf)
    for k, s in enumerate(times):
        if ":" in s:
            sid, f = s.split(":")
            seg = next(x for x in tl.segs if x["id"] == sid)
            t = seg["start"] + float(f) * seg["dur"]
        else:
            t = float(s)
        draw_frame(c, tl, t, el.Events(), pics, Quiet())
        surf.flush()
        surf.write_to_png(str(out / f"{'P' if PORTRAIT else 'L'}{k:02d}_{s.replace(':', '_')}.png"))
    print("total", round(tl.total, 1), "s")


if __name__ == "__main__":
    args = sys.argv[1:]
    only = None
    if "--short" in args:
        i = args.index("--short")
        only = args[i + 1].split(",")
        del args[i:i + 2]
        set_portrait()
    if "--frames" in args:
        i = args.index("--frames")
        stills(*args[:4], args[i + 1:], only)
    else:
        render(*args[:4], only)
