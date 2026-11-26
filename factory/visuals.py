"""Collects one keyframe (and optional video clip) per shot.

Order of preference: Kaggle GPU output → Cloudflare Workers AI backup → placeholder (mock only).
"""
import base64
import io
import shutil
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont

from . import prompts
from .config import has_secret, secret
from .util import log


def _find(folder: Path, name: str):
    if not folder.exists():
        return None
    hits = sorted(folder.rglob(name))
    return hits[0] if hits else None


def cover_resize(img: Image.Image, w: int, h: int) -> Image.Image:
    img = img.convert("RGB")
    scale = max(w / img.width, h / img.height)
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    left, top = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((left, top, left + w, top + h))


def font(size: int, bold=True):
    names = (["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"] if bold
             else ["DejaVuSans.ttf", "arial.ttf"])
    dirs = ["/usr/share/fonts/truetype/dejavu", "C:/Windows/Fonts", "/Library/Fonts", ""]
    for d in dirs:
        for n in names:
            try:
                return ImageFont.truetype(str(Path(d) / n) if d else n, size)
            except OSError:
                continue
    return ImageFont.load_default()


def cloudflare_image(prompt: str, out: Path, cfg: dict):
    acct, token = secret("CF_ACCOUNT_ID"), secret("CF_API_TOKEN")
    b = cfg["backup_images"]
    r = requests.post(f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/{b['model']}",
                      headers={"Authorization": f"Bearer {token}"},
                      json={"prompt": prompt[:2000], "steps": b["steps"]}, timeout=120)
    r.raise_for_status()
    if r.headers.get("content-type", "").startswith("image/"):
        data = r.content
    else:
        data = base64.b64decode(r.json()["result"]["image"])
    v = cfg["video"]
    cover_resize(Image.open(io.BytesIO(data)), v["width"], v["height"]).save(out)


def placeholder_image(shot: dict, out: Path, cfg: dict):
    v = cfg["video"]
    w, h = v["width"], v["height"]
    palette = [(255, 170, 90), (90, 170, 255), (140, 220, 160), (240, 120, 160), (200, 160, 255)]
    c1 = palette[(shot["id"] - 1) % len(palette)]
    img = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(img)
    for y in range(h):
        t = y / h
        d.line([(0, y), (w, y)], fill=tuple(int(c * (1 - 0.6 * t)) for c in c1))
    # a simple Leo: round body, big blue eye, orange scarf
    cx, cy = w // 2, int(h * 0.55)
    d.ellipse([cx - 230, cy - 230, cx + 230, cy + 230], fill=(245, 245, 245), outline=(60, 60, 60), width=6)
    d.ellipse([cx - 110, cy - 150, cx + 110, cy + 30], fill=(40, 60, 90))
    d.ellipse([cx - 70, cy - 115, cx + 70, cy - 5], fill=(80, 200, 255))
    d.rounded_rectangle([cx - 200, cy + 90, cx + 200, cy + 150], 25, fill=(255, 130, 40))
    f = font(54)
    d.text((60, 120), f"SHOT {shot['id']}  (placeholder)", font=f, fill="white")
    words, line, y = shot["image_prompt"].split(), "", 220
    small = font(38, bold=False)
    for word in words:
        if d.textlength(line + " " + word, font=small) > w - 120:
            d.text((60, y), line, font=small, fill="white")
            line, y = word, y + 50
        else:
            line = f"{line} {word}".strip()
    d.text((60, y), line, font=small, fill="white")
    img.save(out)


def prepare(script: dict, ep_dir: Path, cfg: dict, mock=False) -> dict:
    """Returns {shot_id: {"image": Path, "clip": Path|None, "source": str}}."""
    gpu_dir, shots_dir = ep_dir / "gpu", ep_dir / "shots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    can_backup = cfg["backup_images"]["provider"] == "cloudflare" and has_secret("CF_ACCOUNT_ID", "CF_API_TOKEN")
    media = {}
    for shot in script["shots"]:
        tag = f"shot{shot['id']:02d}"
        img_out, source = shots_dir / f"{tag}.png", ""
        gpu_img = _find(gpu_dir, f"{tag}.png")
        if gpu_img:
            v = cfg["video"]
            cover_resize(Image.open(gpu_img), v["width"], v["height"]).save(img_out)
            source = "kaggle"
        elif mock:
            placeholder_image(shot, img_out, cfg)
            source = "placeholder"
        elif can_backup:
            cloudflare_image(prompts.image_prompt(shot, cfg), img_out, cfg)
            source = "cloudflare"
        else:
            raise RuntimeError(f"No image for {tag}: Kaggle output missing and no Cloudflare backup keys")
        clip = None
        gpu_clip = _find(gpu_dir, f"{tag}.mp4")
        if gpu_clip:
            clip = shots_dir / f"{tag}.mp4"
            shutil.copy(gpu_clip, clip)
        media[shot["id"]] = {"image": img_out, "clip": clip, "source": source}
        log.info("  %s: image from %s%s", tag, source, ", video clip" if clip else "")
    return media
