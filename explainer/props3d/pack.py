"""Turn rendered clips (folders of WebP pictures) into the library the video maker uses: one zip per object.

    python pack.py <raw_dir> <library/props> [names]        (main venv)

Finds where the object itself is in the picture (without its soft shadow), so it can be placed exactly on the floor.
"""
import io
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image


def measure(folder, info):
    files = sorted(folder.glob("[0-9][0-9][0-9].webp"))
    lo, hi = np.array([1.0, 1.0]), np.array([0.0, 0.0])
    for f in files[::max(1, len(files) // 12)]:
        im = Image.open(f)
        a = np.asarray(im.convert("RGBA")).astype(int)
        solid = (a[..., :3].max(2) > 26) if info.get("blend") == "add" else (a[..., 3] > 120) & (a[..., :3].max(2) > 9)
        ys, xs = np.nonzero(solid)
        if not len(xs):
            continue
        h, w = solid.shape
        lo = np.minimum(lo, [np.percentile(xs, 0.05) / w, np.percentile(ys, 0.05) / h])
        hi = np.maximum(hi, [np.percentile(xs, 99.95) / w, np.percentile(ys, 99.95) / h])
    return [round(float(v), 4) for v in (*lo, *hi)], len(files)


def clean_shadow(f):
    """The soft shadow fades out well before the edge of the picture: no visible square around the object."""
    a = np.asarray(Image.open(f).convert("RGBA")).astype(np.float32); h, w = a.shape[:2]
    ramp = lambda n: np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / (n * 0.26), 0, 1)   # noqa: E731
    k = np.minimum.outer(ramp(h), ramp(w)); kx = ramp(w)[None, :]; ky = ramp(h)[:, None]; k = kx * kx * (3 - 2 * kx) * np.minimum(1, ky * 2.2) ** 1.5
    dark = np.clip(1 - a[..., :3].max(2) / 40, 0, 1) * np.clip((246 - a[..., 3]) / 14, 0, 1)
    soft = np.maximum(0, a[..., 3] - 7) * k
    a[..., 3] = a[..., 3] * (1 - dark) + soft * dark
    b = io.BytesIO(); Image.fromarray(a.clip(0, 255).astype(np.uint8), "RGBA").save(b, "WEBP", quality=92, alpha_quality=92, method=4)
    return b.getvalue()


def main():
    raw, dst = Path(sys.argv[1]), Path(sys.argv[2])
    names = sys.argv[3].split(",") if len(sys.argv) > 3 else [p.name for p in sorted(raw.iterdir()) if (p / "info.json").exists()]
    dst.mkdir(parents=True, exist_ok=True)
    for n in names:
        d = raw / n
        info = json.loads((d / "info.json").read_text())
        info["box"], have = measure(d, info)
        if have != info["frames"]:
            print(f"{n}: only {have} of {info['frames']} pictures, skipped"); continue
        with zipfile.ZipFile(dst / f"{n}.zip.part", "w", zipfile.ZIP_STORED) as z:
            z.writestr("info.json", json.dumps(info))
            files = sorted(d.glob("[0-9][0-9][0-9].webp"))
            if info.get("ground") and info.get("blend") != "add":
                with ThreadPoolExecutor(6) as ex:
                    for f, data in zip(files, ex.map(clean_shadow, files)):
                        z.writestr(f.name, data)
            else:
                for f in files:
                    z.write(f, f.name)
        (dst / f"{n}.zip.part").replace(dst / f"{n}.zip")
        print(f"{n}: {info['frames']} pictures, {(dst / f'{n}.zip').stat().st_size / 1e6:.1f} MB, box {info['box']}", flush=True)


if __name__ == "__main__":
    main()
