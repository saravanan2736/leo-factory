"""Render every object to its final clip and pack it into the library (main venv; laptop with a graphics card).

    python make_library.py [names,...] [--jobs 2]

Finished objects are skipped, so it can be stopped and started again. To make one again, delete its folder in work/library/raw.
Afterwards: rclone copy work/library/props + bg to Drive 0_library, then run the workflow with library=yes (sends it to Kaggle).
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BLENDER = ROOT / "work/b3d/venv/Scripts/python.exe"
RAW, LIB = ROOT / "work/library/raw", ROOT / "work/library/props"


def one(n):
    if (LIB / f"{n}.zip").exists() and (RAW / n / "info.json").exists():
        return
    t0 = time.time()
    for tries in range(2):
        r = subprocess.run([str(BLENDER), "render.py", "clip", n, str(RAW)], cwd=HERE, capture_output=True, text=True, errors="replace")
        if (RAW / n / "info.json").exists():
            break
    else:
        print(f"{n}: FAILED {r.stdout[-300:]} {r.stderr[-600:]}", flush=True); return
    p = subprocess.run([sys.executable, "pack.py", str(RAW), str(LIB), n], cwd=HERE, capture_output=True, text=True, errors="replace")
    print((p.stdout.strip() or p.stderr[-400:]), f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 2
    names = args[0].split(",") if args and not args[0].isdigit() else [
        line.split()[0] for line in subprocess.run([str(BLENDER), "render.py", "list"], cwd=HERE, capture_output=True, text=True).stdout.splitlines() if line.strip()]
    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(one, names))
    print("done", len(list(LIB.glob("*.zip"))), "objects,", round(sum(f.stat().st_size for f in LIB.glob("*.zip")) / 1e6), "MB", flush=True)
