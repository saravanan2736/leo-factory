"""Render an episode on a free Kaggle CPU notebook, so GitHub only spends minutes on the quick steps.

  start(code, script_path, voice_dir) → uploads code + script + voice as a private Kaggle dataset,
                                        starts a private notebook that renders the Shorts (and the long video, if any)
  status(kernel)                      → running | complete | error | unknown
  download(kernel, dest)              → the finished mp4 files (plus check.json)

Auth: KAGGLE_USERNAME and KAGGLE_API_TOKEN (or KAGGLE_KEY) in the environment (GitHub secrets).
"""
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = ["engine_long.py", "engine_short.py", "audio.py", "pics.py", "images.py", "pc.py", "world.py"]

# Runs on Kaggle. Finds the input dataset, installs cairo, renders everything in parallel into /kaggle/working.
KERNEL = r'''
import json, os, shutil, subprocess, sys, time
from pathlib import Path

t0 = time.time()
inp = next(p.parent for p in Path("/kaggle/input").rglob("script.json"))
print("input:", inp, flush=True)
subprocess.run("apt-get -qq update && apt-get -qq install -y libcairo2-dev pkg-config ffmpeg "
               "fonts-noto-core fonts-dejavu-core > /dev/null", shell=True, check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycairo"], check=True)
work = Path("/kaggle/temp/sab"); shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
for f in inp.iterdir():
    shutil.copy(f, work / f.name)
out = Path("/kaggle/working"); out.mkdir(exist_ok=True)
script = json.loads((work / "script.json").read_text(encoding="utf-8"))
pics = script.get("format") == "pics"
if pics:   # AI pictures first, on the GPU
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers", "transformers", "accelerate"],
                   check=True)
    r = subprocess.run([sys.executable, "images.py", "script.json", str(work / "img")], cwd=work)
    print(f"pictures: exit {r.returncode}, {(time.time() - t0) / 60:.1f} min", flush=True)
jobs = ([] if script.get("shorts_only") else [("long.mp4", [])]) + [(f"short_{i}.mp4", ["--short", ",".join(s["segments"])])
                             for i, s in enumerate(script.get("shorts", []), 1)]
cpus = os.cpu_count() or 4
print("cpus:", cpus, "jobs:", [j[0] for j in jobs], flush=True)
running, results = [], {}
pending = list(jobs)
while pending or running:
    while pending and len(running) < cpus:
        name, extra = pending.pop(0)
        log = open(out / (name + ".log"), "w")
        renderer = {"pc": "pc.py", "world": "world.py"}.get(script.get("format"), "engine_long.py")
        cmd = (["pics.py", "script.json", str(work), str(work / "img")] if pics else
               [renderer, "script.json", str(work)]) + [str(work / name)] + extra
        p = subprocess.Popen([sys.executable] + cmd,
                             cwd=work, stdout=log, stderr=subprocess.STDOUT)
        running.append((name, p, log))
    time.sleep(10)
    for item in list(running):
        name, p, log = item
        if p.poll() is not None:
            log.close(); running.remove(item)
            ok = p.returncode == 0 and (work / name).exists()
            results[name] = "ok" if ok else f"failed ({p.returncode})"
            if ok:
                shutil.move(str(work / name), out / name)
            print(name, results[name], f"{(time.time() - t0) / 60:.1f} min", flush=True)
if (work / "check.json").exists():
    shutil.copy(work / "check.json", out / "check.json")
(out / "done.json").write_text(json.dumps({"results": results, "minutes": round((time.time() - t0) / 60, 1)}))
print("done", results, flush=True)
if any(v != "ok" for v in results.values()):
    sys.exit(1)
'''


def _user():
    return os.environ["KAGGLE_USERNAME"]


def _kaggle(*args, check=True):
    r = subprocess.run(["kaggle", *map(str, args)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (r.stdout + r.stderr).strip()
    if check and r.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(map(str, args[:2]))} failed: {out[-600:]}")
    return out


def slugs(code):
    s = f"sab-{code.lower()}"
    return f"{_user()}/{s}-input", f"{_user()}/{s}-render"


def _upload_dataset(ref, files):
    with tempfile.TemporaryDirectory() as d:
        for f in files:
            shutil.copy(f, Path(d) / Path(f).name)
        Path(d, "dataset-metadata.json").write_text(json.dumps({
            "title": ref.split("/")[1], "id": ref, "licenses": [{"name": "CC0-1.0"}]}), encoding="utf-8")
        out = _kaggle("datasets", "create", "-p", d, "-q", check=False)
        if "already exists" in out.lower() or "already in use" in out.lower():
            out = _kaggle("datasets", "version", "-p", d, "-m", time.strftime("%Y-%m-%d %H:%M"), "-q", check=False)
        if "error" in out.lower() and "success" not in out.lower():
            raise RuntimeError(f"Kaggle dataset upload failed: {out[-600:]}")
    print("kaggle dataset:", out[-200:])


def _wait_ready(ref, minutes=15):
    for _ in range(minutes * 4):
        out = _kaggle("datasets", "status", ref, check=False).lower()
        if "ready" in out:
            return
        if "403" in out or "forbidden" in out:   # some tokens can't ask for status: just give it time
            print("dataset status not allowed for this token; waiting 4 minutes instead")
            time.sleep(240)
            return
        time.sleep(15)
    raise RuntimeError(f"Kaggle dataset {ref} not ready after {minutes} min")


def start(code, script_path, voice_dir):
    """Upload inputs and start the render notebook. Returns the notebook ref (user/slug).
    Picture episodes (script "format": "pics") get a GPU for the AI pictures."""
    data_ref, kernel_ref = slugs(code)
    gpu = json.loads(Path(script_path).read_text(encoding="utf-8")).get("format") == "pics"
    files = [HERE / f for f in CODE] + [script_path] + [p for p in Path(voice_dir).iterdir() if p.is_file()]
    _upload_dataset(data_ref, files)
    _wait_ready(data_ref)
    time.sleep(30)  # a new dataset version takes a moment to become attachable
    meta = {"id": kernel_ref, "title": kernel_ref.split("/")[1], "code_file": "render.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": [data_ref], "competition_sources": [], "kernel_sources": []}
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    with tempfile.TemporaryDirectory() as d:
        Path(d, "render.py").write_text(KERNEL, encoding="utf-8")
        Path(d, "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        out = _kaggle("kernels", "push", "-p", d, check=False)
    if "success" not in out.lower():
        raise RuntimeError(f"Kaggle notebook push failed: {out[-600:]}")
    print("kaggle render started:", kernel_ref)
    return kernel_ref


def status(kernel_ref):
    text = _kaggle("kernels", "status", kernel_ref, check=False).lower()
    if "complete" in text:
        return "complete"
    if "error" in text or "cancel" in text:
        return "error"
    if "running" in text or "queued" in text:
        return "running"
    print("unexpected Kaggle status:", text[-300:])
    return "unknown"


def download(kernel_ref, dest):
    dest = Path(dest)
    shutil.rmtree(dest, ignore_errors=True); dest.mkdir(parents=True)
    _kaggle("kernels", "output", kernel_ref, "-p", dest, "-o")
    return dest
