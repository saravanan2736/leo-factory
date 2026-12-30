"""Render the 3D objects to transparent clips (WebP frames) for the Shorts library.

    python render.py list
    python render.py sheet <out.png> [names]         quick look at many objects (small, one view each)
    python render.py views <out.png> <name>          one object at five moments of its clip
    python render.py clip <name> <out_dir> [--size 860] [--samples 48] [--frames 72]
                                                     → out_dir/<name>/000.webp ... + info.json

Run with Blender's Python (work/b3d/venv). Each object is a function in the props_*.py files, registered with @prop:
it builds the model and returns a function anim(u) (u = 0..1 through the clip), or None if it only turns.
  swing = the clip turns the object from -swing to +swing degrees (played back and forth)
  loop  = the clip is one full cycle of the mechanism (played round and round)
"""
import argparse
import glob
import importlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bpy  # noqa: E402

import kit as K  # noqa: E402

PROPS = {}


def prop(name, swing=0.0, loop=False, yaw=0.0, frames=None, cam=None, tags="", ground=True, studio=None, fit=0.86,
         blend="over", samples=48):
    def deco(fn):
        PROPS[name] = dict(fn=fn, swing=swing, loop=loop, yaw=yaw, frames=frames, cam=cam or {}, tags=tags, ground=ground,
                           studio=studio or {}, fit=fit, blend=blend, samples=samples)
        return fn
    return deco


sys.modules["props_registry"] = sys.modules[__name__]
sys.modules.setdefault("render", sys.modules[__name__])


def load_props():
    for f in sorted(glob.glob(str(HERE / "props_*.py"))):
        try:
            importlib.import_module(Path(f).stem)
        except Exception as ex:      # one unfinished file must not stop the others
            print(f"!! {Path(f).name} not loaded: {type(ex).__name__}: {ex}", file=sys.stderr, flush=True)


def build(name, size, samples, transparent=True):
    p = PROPS[name]
    K.reset()
    add = p["blend"] == "add"      # light only (fire): rendered on black, added on top of the video
    K.studio(res=(size, size), samples=samples, transparent=transparent and not add, ground=p["ground"] and not add, **p["studio"])
    if add:
        K.black_background()
    before = set(bpy.data.objects)
    anim = p["fn"]()
    root = bpy.data.objects.new("root", None); bpy.context.collection.objects.link(root)
    for o in list(bpy.data.objects):
        if o not in before and o is not root and o.parent is None and o.type != "CAMERA":
            o.parent = root
    if p["ground"]:                # stand it on the floor
        bpy.context.view_layer.update()
        z = min((o.matrix_world @ K.Vector(c)).z for o in bpy.data.objects if o.type == "MESH" and not o.name.startswith("ground")
                for c in o.bound_box)
        root.location.z = -z
    if not bpy.context.scene.camera:
        K.camera(**p["cam"])

    def pose(u):
        a = p["yaw"] + (p["swing"] * (2 * u - 1) if p["swing"] and not p["loop"] else 0)
        if p["swing"] and p["loop"]:
            a += p["swing"] * math.sin(2 * math.pi * u)
        root.rotation_euler = (0, 0, math.radians(a))
        if anim:
            anim(u)
    if p["fit"]:
        K.fit_camera((0, 0.25, 0.5, 0.75, 1), pose, p["fit"])
    return pose


def soften_edges(im, m=0.07):
    """Fade the soft shadow out before it reaches the edge of the picture, so it never ends in a hard line."""
    import numpy as np
    from PIL import Image
    a = np.asarray(im).astype(np.float32)
    h, w = a.shape[:2]
    ramp = lambda n: np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / (n * m), 0, 1)   # noqa: E731
    k = np.minimum.outer(ramp(h), ramp(w)); k = k * k * (3 - 2 * k)
    dark = np.clip(1 - a[..., :3].max(2) / 40, 0, 1)              # only near-black, half see-through pixels are shadow
    a[..., 3] *= 1 - (1 - k) * dark
    return Image.fromarray(a.astype(np.uint8), "RGBA")


LOCK = Path(tempfile.gettempdir()) / "b3d_gpu.lock"


def shoot(path):
    """Render one picture; several of these programs may run at once, but only one uses the graphics card at a time."""
    s = bpy.context.scene
    s.render.filepath = str(path)
    t0 = time.time()
    while True:
        try:
            os.close(os.open(LOCK, os.O_CREAT | os.O_EXCL)); break
        except (FileExistsError, PermissionError):
            try:
                if time.time() - LOCK.stat().st_mtime > 60:   # left behind by a program that was stopped
                    LOCK.unlink()
            except OSError:
                pass
            if time.time() - t0 > 600:
                raise RuntimeError("graphics card busy for 10 minutes")
            time.sleep(0.03)
    try:
        bpy.ops.render.render(write_still=True)
    finally:
        try:
            LOCK.unlink()
        except OSError:
            pass


def silent(fn, *a):
    """Blender prints a line per frame; keep the log readable."""
    fd = os.dup(1); null = os.open(os.devnull, os.O_WRONLY); os.dup2(null, 1)
    try:
        return fn(*a)
    finally:
        os.dup2(fd, 1); os.close(fd); os.close(null)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("a", nargs="?"); ap.add_argument("b", nargs="?")
    ap.add_argument("--size", type=int, default=0); ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--frames", type=int, default=0); ap.add_argument("--u", type=float, default=0.62)
    ap.add_argument("--cols", type=int, default=5)
    o = ap.parse_args()
    load_props()
    from PIL import Image, ImageChops
    if o.cmd == "list":
        for k, v in PROPS.items():
            print(k, "loop" if v["loop"] else f"swing {v['swing']}", v["tags"])
        return
    tmp = Path(tempfile.mkdtemp(prefix="b3d_"))
    if o.cmd == "sheet":
        names = o.b.split(",") if o.b else list(PROPS)
        size = o.size or 420
        cols = min(o.cols, len(names)); rows = -(-len(names) // cols)
        sheet = Image.new("RGB", (cols * size, rows * size))
        for y in range(sheet.height):   # a mid-tone backdrop like the ones in the videos
            k = (y % size) / size
            sheet.paste((int(52 + 60 * k), int(70 + 62 * k), int(96 + 60 * k)), (0, y, sheet.width, y + 1))
        for i, n in enumerate(names):
            t0 = time.time()
            try:
                pose = silent(build, n, size, o.samples or 40); t1 = time.time()
                pose(o.u); silent(shoot, tmp / f"{n}.png")
                im = Image.open(tmp / f"{n}.png").convert("RGBA")
                at = ((i % cols) * size, (i // cols) * size)
                if PROPS[n]["blend"] == "add":
                    under = sheet.crop((*at, at[0] + size, at[1] + size))
                    sheet.paste(ImageChops.add(under, im.convert("RGB")), at)
                else:
                    im = soften_edges(im); sheet.paste(im, at, im)
                print(f"{n}: built {t1 - t0:.1f}s, rendered {time.time() - t1:.1f}s", flush=True)
            except Exception as ex:
                import traceback
                print(f"{n}: FAILED {ex}"); traceback.print_exc()
        sheet.save(o.a)
        return
    if o.cmd == "views":            # one object from the start, middle and end of its clip
        size = o.size or 480
        pose = silent(build, o.b, size, o.samples or 40)
        us = (0, 0.25, 0.5, 0.75, 1) if not PROPS[o.b]["loop"] else (0, 0.2, 0.4, 0.6, 0.8)
        sheet = Image.new("RGB", (size * len(us), size), (84, 104, 130))
        for i, u in enumerate(us):
            pose(u); silent(shoot, tmp / "v.png")
            im = Image.open(tmp / "v.png").convert("RGBA"); sheet.paste(im, (i * size, 0), im)
        sheet.save(o.a)
        return
    if o.cmd == "clip":
        p = PROPS[o.a]
        size, n = o.size or 860, o.frames or p["frames"] or (96 if p["loop"] else 72)
        out = Path(o.b) / o.a; out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        pose = silent(build, o.a, size, o.samples or p["samples"])
        for f in range(n):
            dst = out / f"{f:03d}.webp"
            if dst.exists():
                continue
            pose(f / n if p["loop"] else f / max(1, n - 1))
            silent(shoot, tmp / "f.png")
            im = Image.open(tmp / "f.png").convert("RGBA")
            im = im.convert("RGB") if p["blend"] == "add" else soften_edges(im)
            im.save(str(dst) + ".part", "WEBP", quality=90, alpha_quality=92, method=4)
            os.replace(str(dst) + ".part", dst)
        (out / "info.json").write_text(json.dumps({"name": o.a, "frames": n, "size": size, "loop": p["loop"], "swing": p["swing"],
                                                   "ground": p["ground"], "blend": p["blend"]}))
        print(f"{o.a}: {n} frames in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
