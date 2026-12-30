"""Send new or changed objects to Drive (0_library/props) in a compact size: same look, about 40 % smaller.

    python send_library.py          (main venv; needs rclone)     then run the GitHub workflow with library=yes

work/library/sent.json remembers what was sent, so only new or re-made objects go out.
"""
import io
import json
import subprocess
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

LIB = Path(__file__).resolve().parents[2] / "work/library"
REMOTE = "gdrive:ScarfAndBolts/0_library"


def compact(src):
    dst = LIB / "send" / src.name; dst.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(src) as a, zipfile.ZipFile(str(dst) + ".part", "w", zipfile.ZIP_STORED) as b:
        for n in a.namelist():
            d = a.read(n)
            if n.endswith(".webp"):
                o = io.BytesIO(); Image.open(io.BytesIO(d)).save(o, "WEBP", quality=74, alpha_quality=80, method=5); d = min(d, o.getvalue(), key=len)
            b.writestr(n, d)
    Path(str(dst) + ".part").replace(dst)
    return src.name


if __name__ == "__main__":
    book = LIB / "sent.json"; sent = json.loads(book.read_text()) if book.exists() else {}
    key = lambda f: f"{f.stat().st_size}-{int(f.stat().st_mtime)}"   # noqa: E731
    files = [f for f in sorted((LIB / "props").glob("*.zip"))]
    if not sent:                       # first time: whatever Drive already has in full is fine
        there = {e["Name"]: e["Size"] for e in json.loads(subprocess.run(["rclone", "lsjson", f"{REMOTE}/props"], capture_output=True, text=True).stdout or "[]")}
        sent = {f.name: key(f) for f in files if there.get(f.name) == f.stat().st_size}
    todo = [f for f in files if sent.get(f.name) != key(f)]; keys = {f.name: key(f) for f in todo}
    print(len(todo), "objects to send,", len(sent), "already there", flush=True)
    with ProcessPoolExecutor(5) as ex:
        list(ex.map(compact, todo))
    print(round(sum((LIB / "send" / n).stat().st_size for n in keys) / 1e6), "MB", flush=True)
    bad = []
    for n, k in keys.items():
        for tries in range(4):
            r = subprocess.run(["rclone", "copyto", str(LIB / "send" / n), f"{REMOTE}/props/{n}", "--retries", "3", "--timeout", "60s"], capture_output=True, text=True, errors="replace")
            if r.returncode == 0:
                sent[n] = k; book.write_text(json.dumps(sent)); print("sent", n, flush=True); break
        else:
            bad.append(n); print("NOT sent", n, r.stderr[-200:], flush=True)
    sys.exit(1 if bad else 0)
