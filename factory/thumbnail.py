"""Thumbnails: vertical (Shorts/Reels cover) and 16:9 (compilations / regular videos)."""
from pathlib import Path

from PIL import Image, ImageDraw

from .visuals import cover_resize, font


def _wrap(draw, text, fnt, max_w):
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=fnt) <= max_w:
            line = trial
        else:
            if line:
                lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines[:3]


def _make(src: Path, title: str, size, out: Path, top: bool):
    w, h = size
    img = cover_resize(Image.open(src), w, h)
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    band = int(h * (0.30 if top else 0.42))
    for y in range(band):  # dark gradient behind the title for readability
        a = int(190 * (1 - y / band))
        yy = y if top else h - 1 - y
        od.line([(0, yy), (w, yy)], fill=(0, 0, 0, a))
    img = Image.alpha_composite(img.convert("RGBA"), overlay)
    d = ImageDraw.Draw(img)
    fsize = int(w * (0.095 if top else 0.075))
    fnt = font(fsize)
    lines = _wrap(d, title.upper(), fnt, int(w * 0.88))
    y = int(h * 0.06) if top else h - int(h * 0.06) - len(lines) * int(fsize * 1.15)
    for line in lines:
        tw = d.textlength(line, font=fnt)
        d.text(((w - tw) / 2, y), line, font=fnt, fill=(255, 220, 60),
               stroke_width=max(4, fsize // 12), stroke_fill=(0, 0, 0))
        y += int(fsize * 1.15)
    img.convert("RGB").save(out, quality=92)


def make_thumbnails(src_image: Path, title: str, out_dir: Path, cfg: dict) -> list[Path]:
    v = cfg["video"]
    vert, wide = out_dir / "thumbnail_vertical.jpg", out_dir / "thumbnail_16x9.jpg"
    _make(src_image, title, (v["width"], v["height"]), vert, top=True)
    _make(src_image, title, (1280, 720), wide, top=False)
    return [vert, wide]
